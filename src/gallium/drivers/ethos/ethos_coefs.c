/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#include "util/u_inlines.h"

#include "ethos_coefs.h"
#include "mlw_codec/mlw_encode.h"
#include "ethos_ml.h"

static void
fill_scale_and_biases(struct ethos_subgraph *subgraph, struct ethos_operation *operation, uint8_t **scales, long *scales_size)
{
   struct pipe_transfer *transfer_in;
   int32_t *biases = pipe_buffer_map(subgraph->base.context, operation->conv.bias_tensor,
                                     PIPE_MAP_READ, &transfer_in);
   unsigned idx = 0;

   *scales_size = ALIGN(operation->ofm.shape.depth * 10, 16);
   *scales = malloc(*scales_size);
   memset(*scales, 0, *scales_size);

   for (unsigned i = 0; i < operation->ofm.shape.depth; i++) {
      uint64_t bias = biases[i];
      double conv_scale = ((double)operation->ifm.scale * (double)operation->kernel.scale) / (double)operation->ofm.scale;
      uint32_t shift;
      int scale = ethos_quantize_scale(conv_scale, &shift);

      DBG("%.17g %.17g %.17g conv_scale %.17g bias %ld scale %x shift %d\n", operation->ifm.scale, operation->kernel.scale, operation->ofm.scale, conv_scale, bias, scale, shift);

      (*scales)[idx++] = (bias >> (0 * 8)) & 0xFF;
      (*scales)[idx++] = (bias >> (1 * 8)) & 0xFF;
      (*scales)[idx++] = (bias >> (2 * 8)) & 0xFF;
      (*scales)[idx++] = (bias >> (3 * 8)) & 0xFF;
      (*scales)[idx++] = (bias >> (4 * 8)) & 0xFF;

      (*scales)[idx++] = (scale >> (0 * 8)) & 0xFF;
      (*scales)[idx++] = (scale >> (1 * 8)) & 0xFF;
      (*scales)[idx++] = (scale >> (2 * 8)) & 0xFF;
      (*scales)[idx++] = (scale >> (3 * 8)) & 0xFF;

      (*scales)[idx++] = shift & 0x3F;
   }

   pipe_buffer_unmap(subgraph->base.context, transfer_in);
}

static void
calculate_weights_strides(struct ethos_operation *operation, int out_strides[4])
{
   if (operation->kernel.depthwise) {
      out_strides[0] = 1;
      out_strides[1] = operation->ofm.shape.depth * operation->kernel.height;
      out_strides[2] = operation->ofm.shape.depth;
      out_strides[3] = operation->ofm.shape.depth * operation->kernel.width;
   } else {
      out_strides[3] = 1;
      out_strides[2] = out_strides[3] * operation->ifm.shape.depth;
      out_strides[1] = out_strides[2] * operation->kernel.width;
      out_strides[0] = out_strides[1] * operation->kernel.height;
   }
}

static void
fill_weights(struct ethos_subgraph *subgraph, struct ethos_operation *operation, uint8_t **weights, long *weights_size)
{
   int brick_strides[4] = {0};
   unsigned input_channels = operation->ifm.shape.depth;

   if (operation->kernel.depthwise)
      input_channels = 1;

   calculate_weights_strides(operation, brick_strides);

   struct pipe_transfer *transfer_in;
   uint8_t *input_weights_8 = pipe_buffer_map(subgraph->base.context, operation->conv.weight_tensor,
                                              PIPE_MAP_READ, &transfer_in);
   int16_t *input_weights = malloc(pipe_buffer_size(operation->conv.weight_tensor) * sizeof(*input_weights));
   for (int i = 0; i < pipe_buffer_size(operation->conv.weight_tensor); i++) {
      if (operation->kernel.is_signed)
         input_weights[i] = (int8_t)input_weights_8[i] - operation->kernel.zero_point;
      else
         input_weights[i] = input_weights_8[i] - operation->kernel.zero_point;

      // DBG("%04d %04d", i, input_weights[i]);
   }
   pipe_buffer_unmap(subgraph->base.context, transfer_in);

   long padded_size = 0;
   *weights_size = mlw_reorder_encode(
      IFM_UBLOCK.depth,
      OFM_UBLOCK.depth,
      operation->ofm.shape.depth,
      operation->kernel.height,
      operation->kernel.width,
      input_channels,
      brick_strides,
      input_weights,
      OFM_BLOCK_CONFIG.depth,
      operation->kernel.depthwise,
      operation->conv.part_kernel_first,
      8 /* ifm_bitdepth */,
      8 /* decomp_h */,
      8 /* decomp_w */,
      weights,
      &padded_size,
      DBG_ENABLED(ETHOS_DBG_MSGS));

   DBG("output_length %ld padded_length %ld\n", *weights_size, padded_size);

   free(input_weights);
}

void
fill_coefs(struct ethos_subgraph *subgraph,
           struct ethos_operation *operation)
{
   uint8_t *scales = NULL;
   fill_scale_and_biases(subgraph, operation, &scales, &operation->conv.scales[0].size);
   operation->conv.scales[0].region = COEFS_REGION;
   operation->conv.scales[0].address = subgraph->coefs_used;
   subgraph->coefs_used += ALIGN_POT(operation->conv.scales[0].size, 16);
   subgraph->coefs = realloc(subgraph->coefs, subgraph->coefs_used);
   memcpy(subgraph->coefs + operation->conv.scales[0].address, scales, operation->conv.scales[0].size);
   free(scales);

   uint8_t *weights = NULL;
   fill_weights(subgraph, operation, &weights, &operation->conv.weights[0].size);
   operation->conv.weights[0].region = COEFS_REGION;
   operation->conv.weights[0].address = subgraph->coefs_used;
   subgraph->coefs_used += ALIGN_POT(operation->conv.weights[0].size, 16);
   subgraph->coefs = realloc(subgraph->coefs, subgraph->coefs_used);
   memcpy(subgraph->coefs + operation->conv.weights[0].address, weights, operation->conv.weights[0].size);
   free(weights);

   DBG("scales_size %ld weights_size %ld\n", operation->conv.scales[0].size, operation->conv.weights[0].size);
}
