/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#include "pipe/p_defines.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/macros.h"
#include "util/u_dynarray.h"
#include "util/u_inlines.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <xf86drm.h>

#include "drm-uapi/ethos_accel.h"

#include "ethos_ml.h"
#include "ethos_cmd.h"
#include "ethos_lower.h"
#include "ethos_registers.h"

#define SHRAM_BANKS 48
#define SHRAM_RESERVED_OUTPUT_BANKS 2
#define SHRAM_RESERVED_UNUSED_BANKS 2
#define SHRAM_TOTAL_BANKS (SHRAM_BANKS - SHRAM_RESERVED_UNUSED_BANKS)
#define SHRAM_BANK_SIZE_BYTES 1024
#define ACC_BITS 32  /* Use for now always 32-bit accumulators */
#define IFM_GRANULE 8
#define ACC_GRANULE 16

struct ethos_block IFM_UBLOCK = {2, 2, 8};
struct ethos_block OFM_UBLOCK = {2, 2, 8};

// Smallest block, should always work
struct ethos_block OFM_BLOCK_CONFIG = {1, 1, 8};

void
ethos_dump_buffer(const uint8_t *ptr, char *name, int operation_nr,
                int suboperation_nr, int offset, unsigned size)
{
   char buffer[255];

   snprintf(buffer, sizeof(buffer), "mesa-%s-%03u-%03u.bin", name, operation_nr,
            suboperation_nr);

   FILE *f = fopen(buffer, "wb");
   assert(f);
   fwrite(ptr + offset, 1, size, f);
   if (ferror(f)) {
      DBG("Error in writing to file: %s\n", strerror(errno));
   }
   fflush(f);
   fclose(f);
}

void
ethos_register_tensor(struct ethos_subgraph *subgraph,
                      const struct pipe_tensor *ptensor)
{
   struct ethos_tensor new_tensor = {0};
   new_tensor.index = ptensor->index;
   new_tensor.shape.height = ptensor->dims[1];
   new_tensor.shape.width = ptensor->dims[2];
   new_tensor.shape.depth = ptensor->dims[3];
   util_dynarray_append(&subgraph->tensors, struct ethos_tensor, new_tensor);
}

void
ethos_allocate_feature_map(struct ethos_subgraph *subgraph, struct ethos_feature_map *feature_map)
{
   struct ethos_tensor *tensor = ethos_find_tensor(subgraph, feature_map->tensor_idx);
   unsigned size;

   if (tensor->layout == ETHOS_LAYOUT_NHWC) {
      size = tensor->shape.width * tensor->shape.height * tensor->shape.depth;
   } else if (tensor->layout == ETHOS_LAYOUT_NHCWB16) {
      size = tensor->shape.width * tensor->shape.height * ALIGN(tensor->shape.depth, 16);
   } else {
      assert(0 && "Unsupported layout");
      size = 0; // This should never happen
   }

   assert(tensor);

   if (tensor->size > 0) {
      DBG("Reusing existing feature map for tensor %u\n", feature_map->tensor_idx);
      feature_map->tiles.addresses[0] = tensor->offset;
      return;
   }

   tensor->offset = subgraph->io_used;
   tensor->size = size;
   subgraph->io_used += ALIGN_POT(size, 16);

   feature_map->tiles.addresses[0] = tensor->offset;

   DBG("Allocated feature map for tensor %u at address %u\n", feature_map->tensor_idx, feature_map->tiles.addresses[0]);
}

struct ethos_tensor *
ethos_find_tensor(struct ethos_subgraph *subgraph, unsigned tensor_idx)
{
   util_dynarray_foreach(&subgraph->tensors, struct ethos_tensor, tensor) {
      if (tensor->index == tensor_idx) {
         return tensor;
      }
   }
   return NULL;
}

int
ethos_round_up_to_multiple(int a, int b)
{
   return ((a + b - 1) / b) * b;
}

int
ethos_round_up_divide(int a, int b)
{
   return (a + b - 1) / b;
}

void
ethos_calc_shram_layout(unsigned *ifm_ib_end, unsigned *ab_start)
{
   // Always need IFM space
   unsigned ifm_bytes = IFM_UBLOCK.height * IFM_UBLOCK.width * ethos_round_up_to_multiple((IFM_UBLOCK.depth * 8) / 8, 8);
   unsigned ifm_banks = ethos_round_up_divide(ifm_bytes, SHRAM_BANK_SIZE_BYTES) * 2;
   ifm_banks = ethos_round_up_to_multiple(ifm_banks, IFM_GRANULE);

   // Calculate SHRAM boundaries of the IFM and Accumulators
   int ifm_end = SHRAM_RESERVED_OUTPUT_BANKS + (int)ifm_banks;
   int acc_start = SHRAM_TOTAL_BANKS;

   long long acc_bytes = (OFM_UBLOCK.height * OFM_UBLOCK.width * ethos_round_up_to_multiple(OFM_UBLOCK.depth, 8) * ACC_BITS) / 8;
   long long acc_banks = ethos_round_up_divide(acc_bytes, SHRAM_BANK_SIZE_BYTES) * 2;
   acc_banks = ethos_round_up_to_multiple(acc_banks, ACC_GRANULE);
   acc_start = acc_start - (int)acc_banks;

   // IFM must still fit before accumulators
   assert(ifm_end <= acc_start);

   *ifm_ib_end = ifm_end;
   *ab_start = acc_start;
}

int
ethos_quantize_scale(double scale, uint32_t *shift)
{
    int exponent = 0;
    double significand = frexp(scale, &exponent);
    uint32_t quantized_scale = round(significand * (double)(1LL << 31));
    *shift = 31 - exponent;
    if (*shift > 63)
    {
        if (quantized_scale > exp2(*shift - 63) )
        {
            quantized_scale = quantized_scale >> (*shift - 63);
            *shift = 63;
        }
        else
        {
            // Not possible to get back within bounds, set scale and shift to 0
            // as the shift would shift away all relevant bits anyway.
            quantized_scale = 0;
            *shift = 0;
        }
    }
    else if ( *shift < 0 && quantized_scale < exp2(*shift + 32) )
    {
        quantized_scale = quantized_scale << (0 - *shift);
        *shift = 0;
    }

    return quantized_scale;
}

static bool
tensor_quantization_supported(struct pipe_tensor *tensor)
{
   /*
    * Per-axis quantization not supported, for details see:
    * https://ai.google.dev/edge/litert/models/quantization_spec#per-axis_vs_per-tensor
    */
   return tensor->scales == NULL && tensor->zero_points == NULL;
}

bool
ethos_ml_operation_supported(struct pipe_context *pcontext,
                           const struct pipe_ml_operation *operation)
{
   bool supported = false;

   switch (operation->type) {
   case PIPE_ML_OPERATION_TYPE_CONVOLUTION: {
      struct pipe_tensor *input_tensor = operation->input_tensors[0];
      struct pipe_tensor *weight_tensor = operation->conv.weight_tensor;
      struct pipe_tensor *bias_tensor = operation->conv.bias_tensor;
      struct pipe_tensor *output_tensor = operation->output_tensors[0];

      // Dilation and per-axis quantization not yet implemented
      if (tensor_quantization_supported(input_tensor) &&
          tensor_quantization_supported(weight_tensor) &&
          tensor_quantization_supported(bias_tensor) &&
          tensor_quantization_supported(output_tensor) &&
          operation->conv.dilation_width_factor == 1 &&
          operation->conv.dilation_height_factor == 1)
         supported = true;

      break;
   }
   case PIPE_ML_OPERATION_TYPE_ADD:
      supported = operation->input_tensors[0]->resource == NULL &&
                  operation->input_tensors[1]->resource == NULL;
      break;
   case PIPE_ML_OPERATION_TYPE_POOLING:
   case PIPE_ML_OPERATION_TYPE_STRIDED_SLICE:
   case PIPE_ML_OPERATION_TYPE_PAD:
   case PIPE_ML_OPERATION_TYPE_RESIZE:
      supported = true;
      break;
   case PIPE_ML_OPERATION_TYPE_CONCATENATION:
      supported = operation->conc.axis == 3 ||
                  operation->conc.axis == -1;
      break;
   default:
      supported = false;
   }

   return supported;
}

struct pipe_ml_subgraph *
ethos_ml_subgraph_create(struct pipe_context *pcontext,
                       const struct pipe_ml_operation *poperations,
                       unsigned count)
{
   struct pipe_screen *pscreen = pcontext->screen;
   struct ethos_screen *screen = ethos_screen(pscreen);
   struct ethos_subgraph *subgraph;

   subgraph = calloc(1, sizeof(*subgraph));
   subgraph->base.context = pcontext;

   util_dynarray_init(&subgraph->tensors, NULL);
   util_dynarray_init(&subgraph->operations, NULL);

   ethos_lower_graph(subgraph, poperations, count);

   ethos_emit_cmdstream(subgraph);

   struct drm_ethos_cmdstream_bo_create cmd_bo_create = {
		.size = (subgraph->cursor - subgraph->cmdstream) * sizeof(*subgraph->cursor),
		.data = (uintptr_t)subgraph->cmdstream,
	};

   if (DBG_ENABLED(ETHOS_DBG_DUMP_BOS))
      ethos_dump_buffer((uint8_t *)subgraph->cmdstream, "cmdstream", 0, 0, 0, (subgraph->cursor - subgraph->cmdstream) * sizeof(*subgraph->cursor));

   int ret = drmIoctl(screen->fd, DRM_IOCTL_ETHOS_CMDSTREAM_BO_CREATE, &cmd_bo_create);
   assert(ret == 0);

   free(subgraph->cmdstream);

   subgraph->cmdstream_bo = cmd_bo_create.handle;

   DBG("subgraph->coefs_used %d\n", subgraph->coefs_used);
   if (subgraph->coefs_used > 0) {
      subgraph->coefs_rsrc = pipe_buffer_create(pscreen, 0, PIPE_USAGE_DEFAULT, subgraph->coefs_used);
      pipe_buffer_write(subgraph->base.context, subgraph->coefs_rsrc, 0, subgraph->coefs_used, subgraph->coefs);

      free(subgraph->coefs);
      subgraph->coefs = NULL;

      if (DBG_ENABLED(ETHOS_DBG_DUMP_BOS)) {
         struct pipe_transfer *transfer_in;
         uint8_t *buf = pipe_buffer_map(subgraph->base.context, subgraph->coefs_rsrc,
                                                PIPE_MAP_READ, &transfer_in);
         ethos_dump_buffer(buf, "coefs", 0, 0, 0, pipe_buffer_size(subgraph->coefs_rsrc));
         pipe_buffer_unmap(subgraph->base.context, transfer_in);
      }
   }

   DBG("subgraph->io_used %d\n", subgraph->io_used);
   subgraph->io_rsrc = pipe_buffer_create(pscreen, 0, PIPE_USAGE_DEFAULT, subgraph->io_used);

   return &subgraph->base;
}

void
ethos_ml_subgraph_invoke(struct pipe_context *pcontext,
                       struct pipe_ml_subgraph *psubgraph,
                       unsigned inputs_count, unsigned input_idxs[],
                       void *inputs[], bool is_signed[])
{
   struct ethos_screen *screen = ethos_screen(pcontext->screen);
   struct ethos_subgraph *subgraph = (struct ethos_subgraph *)(psubgraph);
   struct drm_ethos_submit submit = {0};
   struct drm_ethos_job job = {0};
   int ret;

   DBG("Processing input\n");

   for (unsigned i = 0; i < inputs_count; i++) {
      struct ethos_tensor *input = ethos_find_tensor(subgraph, input_idxs[i]);
      assert(input);

      DBG("input %d offset %d size %d\n", i, input->offset, input->size);

      if (DBG_ENABLED(ETHOS_DBG_DUMP_BOS))
         ethos_dump_buffer(inputs[i], "input", 0, 0, 0, input->size);

      pipe_buffer_write(pcontext, subgraph->io_rsrc, input->offset, input->size, inputs[i]);
   }

   DBG("Processed input\n");

   DBG("Submitting graph\n");


   if (DBG_ENABLED(ETHOS_DBG_DUMP_BOS)) {
      struct pipe_transfer *transfer_in;
      uint8_t *buf = pipe_buffer_map(subgraph->base.context, subgraph->io_rsrc,
                                    PIPE_MAP_READ, &transfer_in);
      ethos_dump_buffer(buf, "io-before", 0, 0, 0, pipe_buffer_size(subgraph->io_rsrc));
      pipe_buffer_unmap(subgraph->base.context, transfer_in);
   }

   job.cmd_bo = subgraph->cmdstream_bo;

   if (subgraph->coefs_rsrc)
      job.region_bo_handles[COEFS_REGION] = ethos_resource(subgraph->coefs_rsrc)->handle;

   job.region_bo_handles[IO_REGION] = ethos_resource(subgraph->io_rsrc)->handle;

   submit.jobs = (uintptr_t)&job;
   submit.job_count = 1;

   struct timespec start, end;

   clock_gettime(CLOCK_MONOTONIC_RAW, &start);
   ret = drmIoctl(screen->fd, DRM_IOCTL_ETHOS_SUBMIT, &submit);
   DBG("DRM_IOCTL_ETHOS_SUBMIT: %d %d\n", ret, errno);
   assert(ret == 0);

   clock_gettime(CLOCK_MONOTONIC_RAW, &end);
   long long duration_ns = (long long)(end.tv_sec - start.tv_sec) * 1000000000LL + (end.tv_nsec - start.tv_nsec);
   DBG("Submission took %lld ms\n", duration_ns / 1000000);

   struct pipe_transfer *transfer_in;
   pipe_buffer_map(subgraph->base.context, subgraph->io_rsrc, PIPE_MAP_READ, &transfer_in);
   pipe_buffer_unmap(subgraph->base.context, transfer_in);

   clock_gettime(CLOCK_MONOTONIC_RAW, &end);
   duration_ns = (long long)(end.tv_sec - start.tv_sec) * 1000000000LL + (end.tv_nsec - start.tv_nsec);
   DBG("Execution took %lld ms\n", duration_ns / 1000000);

   DBG("Submitted graph\n");
}

void
ethos_ml_subgraph_read_outputs(struct pipe_context *pcontext,
                             struct pipe_ml_subgraph *psubgraph,
                             unsigned outputs_count,
                             unsigned output_idxs[], void *outputsv[],
                             bool is_signed[])
{
   struct ethos_subgraph *subgraph = (struct ethos_subgraph *)(psubgraph);
   uint8_t **outputs = (uint8_t **)outputsv;

   DBG("Processing output\n");

   for (int i = 0; i < outputs_count; i++) {
      struct ethos_tensor *output = ethos_find_tensor(subgraph, output_idxs[i]);

      DBG("output %d offset %d size %d\n", i, output->offset, output->size);

      if (DBG_ENABLED(ETHOS_DBG_DUMP_BOS)) {
         struct pipe_transfer *transfer_in;
         uint8_t *buf = pipe_buffer_map(subgraph->base.context, subgraph->io_rsrc,
                                       PIPE_MAP_READ, &transfer_in);
         ethos_dump_buffer(buf, "io-after", 0, 0, 0, pipe_buffer_size(subgraph->io_rsrc));
         pipe_buffer_unmap(subgraph->base.context, transfer_in);
      }

      pipe_buffer_read(pcontext, subgraph->io_rsrc, output->offset, output->size, outputs[i]);
   }

   DBG("Processed output\n");
}

void
ethos_ml_subgraph_destroy(struct pipe_context *context,
                        struct pipe_ml_subgraph *psubgraph)
{
   struct ethos_subgraph *subgraph = (struct ethos_subgraph *)(psubgraph);

   pipe_resource_reference(&subgraph->io_rsrc, NULL);
   pipe_resource_reference(&subgraph->coefs_rsrc, NULL);

   util_dynarray_fini(&subgraph->operations);
   util_dynarray_fini(&subgraph->tensors);

   free(subgraph);
}
