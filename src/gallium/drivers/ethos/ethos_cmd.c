/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#include <fcntl.h>
#include <math.h>

#include "ethos_cmd.h"
#include "ethos_coefs.h"
#include "ethos_ml.h"
#include "ethos_registers.h"

enum ethos_op_to_scale {
   OP_NONE = 0,
   OP_A = 1,
   OP_B = 2,
};

static void
ethos_ensure_cmdstream(struct ethos_subgraph *subgraph)
{
   if ((subgraph->cursor - subgraph->cmdstream) < (subgraph->cmdstream_used - 2))
      return;

   unsigned cur_size = subgraph->cursor - subgraph->cmdstream;
   subgraph->cmdstream = realloc(subgraph->cmdstream, (subgraph->cmdstream_used + 32) * sizeof(*subgraph->cmdstream));
   subgraph->cursor = subgraph->cmdstream + cur_size;
   subgraph->cmdstream_used += 32;
}

#define EMIT0(cmd, param) do {                                                            \
   ethos_ensure_cmdstream(subgraph);                                                      \
   *(subgraph->cursor++) = cmd | (((param) & 0xFFFF) << 16);                   \
   if (DBG_ENABLED(ETHOS_DBG_MSGS)) fprintf(stderr, "emit0(%s, 0x%x);\n", ethos_get_cmd_name(0, cmd), (param) & 0xFFFF); \
} while(0)

#define EMIT1(cmd, param, offset) do {                                                                         \
   ethos_ensure_cmdstream(subgraph);                                                                           \
   *(subgraph->cursor++) = cmd | 0x4000 | (((param) & 0xFFFF) << 16);                               \
   *(subgraph->cursor++) = (offset) & 0xFFFFFFFF;                                                              \
   if (DBG_ENABLED(ETHOS_DBG_MSGS)) fprintf(stderr, "emit1(%s, 0x%x, 0x%x);\n", ethos_get_cmd_name(1, cmd), (param) & 0xFFFF, (int)(offset)); \
} while(0)

static void
emit_addresses(
    struct ethos_subgraph *subgraph,
    struct ethos_feature_map *feature_map,
    uint32_t cmd_base0, uint32_t cmd_base1, uint32_t cmd_base2, uint32_t cmd_base3)
{
   EMIT1(cmd_base0, 0x0, feature_map->tiles.addresses[0]);
   EMIT1(cmd_base1, 0x0, feature_map->tiles.addresses[1]);
   EMIT1(cmd_base2, 0x0, feature_map->tiles.addresses[2]);
   EMIT1(cmd_base3, 0x0, feature_map->tiles.addresses[3]);
}

static void
emit_tiles(
    struct ethos_subgraph *subgraph,
    struct ethos_feature_map *feature_map,
    uint32_t cmd_height0, uint32_t cmd_height1, uint32_t cmd_width0)
{
   EMIT0(cmd_height0, feature_map->tiles.height_0 - 1);
   EMIT0(cmd_height1, feature_map->tiles.height_1 - 1);
   EMIT0(cmd_width0, feature_map->tiles.width_0 - 1);
}

static void
emit_strides(
    struct ethos_subgraph *subgraph,
    struct ethos_feature_map *feature_map,
    uint32_t cmd_stride_c, uint32_t cmd_stride_y, uint32_t cmd_stride_x)
{
   unsigned elem_size = 1;
   unsigned tensor_x, tensor_y, tensor_c;
   struct ethos_tensor *tensor = ethos_find_tensor(subgraph, feature_map->tensor_idx);

   DBG("tensor %u layout %d\n", feature_map->tensor_idx, tensor->layout);

   if (tensor->layout == ETHOS_LAYOUT_NHCWB16) {
      tensor_x = 16 * elem_size;
      tensor_c = tensor_x * tensor->shape.width;
      tensor_y = elem_size * tensor->shape.width * ALIGN(tensor->shape.depth, 16);
   } else {
      tensor_c = elem_size;
      tensor_x = tensor->shape.depth * tensor_c;
      tensor_y = tensor->shape.width * tensor_x;
   }

   EMIT1(cmd_stride_c, 0x0, tensor_c);
   EMIT1(cmd_stride_y, 0x0, tensor_y);
   EMIT1(cmd_stride_x, 0x0, tensor_x);
}

static void
emit_ifm(struct ethos_subgraph *subgraph, struct ethos_feature_map *feature_map)
{
   EMIT0(NPU_SET_IFM_REGION, IO_REGION);
   emit_addresses(
        subgraph,
        feature_map,
        NPU_SET_IFM_BASE0,
        NPU_SET_IFM_BASE1,
        NPU_SET_IFM_BASE2,
        NPU_SET_IFM_BASE3);

   emit_tiles(
        subgraph, feature_map, NPU_SET_IFM_HEIGHT0_M1, NPU_SET_IFM_HEIGHT1_M1, NPU_SET_IFM_WIDTH0_M1);

   EMIT0(NPU_SET_IFM_DEPTH_M1, feature_map->shape.depth - 1);
   emit_strides(subgraph, feature_map, NPU_SET_IFM_STRIDE_C, NPU_SET_IFM_STRIDE_Y, NPU_SET_IFM_STRIDE_X);
   EMIT0(NPU_SET_IFM_ZERO_POINT, feature_map->zero_point);
}

static void
emit_ifm_precision(struct ethos_subgraph *subgraph,
                   struct ethos_feature_map *feature_map,
                   enum ethos_op_to_scale op_to_scale, uint32_t precision_cmd)
{
   struct ethos_tensor *tensor = ethos_find_tensor(subgraph, feature_map->tensor_idx);
   unsigned prec = 0;

   if (tensor->layout == ETHOS_LAYOUT_NHCWB16)
      prec |= NPU_SET_IFM_PRECISION_FORMAT(1);

   if (feature_map->is_signed)
      prec |= NPU_SET_IFM_PRECISION_ACTIVATION(1); // signed activation

      DBG("op_to_scale: %d\n", op_to_scale);
   prec |= NPU_SET_IFM_PRECISION_SCALE_MODE(op_to_scale);

   EMIT0(precision_cmd, prec);
}

static void
emit_padding(struct ethos_subgraph *subgraph, struct ethos_operation *operation)
{
   EMIT0(NPU_SET_IFM_PAD_TOP, operation->pad.top);
   EMIT0(NPU_SET_IFM_PAD_LEFT, operation->pad.left);
   EMIT0(NPU_SET_IFM_PAD_BOTTOM, operation->pad.bottom);
   EMIT0(NPU_SET_IFM_PAD_RIGHT, operation->pad.right);
}

static void
emit_ofm(struct ethos_subgraph *subgraph, struct ethos_feature_map *feature_map)
{
   EMIT0(NPU_SET_OFM_REGION, IO_REGION);
   emit_addresses(
        subgraph,
        feature_map,
        NPU_SET_OFM_BASE0,
        NPU_SET_OFM_BASE1,
        NPU_SET_OFM_BASE2,
        NPU_SET_OFM_BASE3);
   emit_tiles(
        subgraph, feature_map, NPU_SET_OFM_HEIGHT0_M1, NPU_SET_OFM_HEIGHT1_M1, NPU_SET_OFM_WIDTH0_M1);
   EMIT0(NPU_SET_OFM_HEIGHT_M1, feature_map->shape.height - 1);
   EMIT0(NPU_SET_OFM_WIDTH_M1, feature_map->shape.width - 1);
   EMIT0(NPU_SET_OFM_DEPTH_M1, feature_map->shape.depth - 1);
   emit_strides(subgraph, feature_map, NPU_SET_OFM_STRIDE_C, NPU_SET_OFM_STRIDE_Y, NPU_SET_OFM_STRIDE_X);
   EMIT0(NPU_SET_OFM_ZERO_POINT, feature_map->zero_point);
}

static void
emit_ofm_precision(struct ethos_subgraph *subgraph, struct ethos_operation *operation)
{
   struct ethos_tensor *tensor = ethos_find_tensor(subgraph, operation->ofm.tensor_idx);
   unsigned prec = 0;

   if (tensor->layout == ETHOS_LAYOUT_NHCWB16)
      prec |= NPU_SET_OFM_PRECISION_FORMAT(1);

   if (operation->ofm.is_signed)
      prec |= NPU_SET_OFM_PRECISION_ACTIVATION(1);

   if (operation->type == ETHOS_OPERATION_TYPE_POOLING ||
       operation->type == ETHOS_OPERATION_TYPE_ELTWISE) {
      prec |= NPU_SET_OFM_PRECISION_SCALE_MODE(1);
   }

   prec |= NPU_SET_OFM_PRECISION_ROUND_MODE(operation->round_mode);

   EMIT0(NPU_SET_OFM_PRECISION, prec);
}

static void
emit_kernel(struct ethos_subgraph *subgraph, struct ethos_operation *operation)
{
   EMIT0(NPU_SET_KERNEL_HEIGHT_M1, operation->kernel.height - 1);
   EMIT0(NPU_SET_KERNEL_WIDTH_M1, operation->kernel.width - 1);
   unsigned stride = (operation->kernel.stride_x - 1) & 1;
   stride |= ((operation->kernel.stride_y - 1) & 1) << 1;
   stride |= ((operation->kernel.stride_x - 1) >> 1) << 6;
   stride |= ((operation->kernel.stride_y - 1) >> 1) << 9;
   stride |= (operation->kernel.dilation_x - 1) << 3;
   stride |= (operation->kernel.dilation_y - 1) << 4;
   stride |= operation->conv.part_kernel_first << 2;
   EMIT0(NPU_SET_KERNEL_STRIDE, stride);
}

static void
emit_weights(struct ethos_subgraph *subgraph, struct ethos_operation *operation)
{
   EMIT0(NPU_SET_WEIGHT_REGION, operation->conv.weights[0].region);
   EMIT1(NPU_SET_WEIGHT_BASE, 0x0, operation->conv.weights[0].address);
   EMIT1(NPU_SET_WEIGHT_LENGTH, 0x0, operation->conv.weights[0].size);
}

static void
emit_biases(struct ethos_subgraph *subgraph, struct ethos_operation *operation)
{
   EMIT0(NPU_SET_SCALE_REGION, operation->conv.scales[0].region);
   EMIT1(NPU_SET_SCALE_BASE, 0x0, operation->conv.scales[0].address);
   EMIT1(NPU_SET_SCALE_LENGTH, 0x0, operation->conv.scales[0].size);
}

static void
emit_activation(struct ethos_subgraph *subgraph, struct ethos_operation *operation)
{
   EMIT0(NPU_SET_ACTIVATION, 0x0);

   if (operation->ofm.is_signed) {
      EMIT0(NPU_SET_ACTIVATION_MIN, 0xff80);
      EMIT0(NPU_SET_ACTIVATION_MAX, 0x7f);
   } else {
      EMIT0(NPU_SET_ACTIVATION_MIN, 0x00);
      EMIT0(NPU_SET_ACTIVATION_MAX, 0xff);
   }
}

static void
emit_block_config(struct ethos_subgraph *subgraph, struct ethos_operation *operation)
{
   EMIT0(NPU_SET_OFM_BLK_HEIGHT_M1, OFM_BLOCK_CONFIG.height - 1);
   EMIT0(NPU_SET_OFM_BLK_WIDTH_M1, OFM_BLOCK_CONFIG.width - 1);
   EMIT0(NPU_SET_OFM_BLK_DEPTH_M1, OFM_BLOCK_CONFIG.depth - 1);
}

static void
emit_shram_registers(struct ethos_subgraph *subgraph, struct ethos_operation *operation)
{
   unsigned ifm_ib_end, ab_start;
   ethos_calc_shram_layout(&ifm_ib_end, &ab_start);

   EMIT0(NPU_SET_IFM_IB_END, ifm_ib_end);
   EMIT0(NPU_SET_AB_START, ab_start);

   if (operation->type == ETHOS_OPERATION_TYPE_ELTWISE) {
      EMIT0(NPU_SET_IFM2_IB_START, 0x12);
   }

   EMIT0(NPU_SET_ACC_FORMAT, 0x0);
}

static void
emit_common(struct ethos_subgraph *subgraph, struct ethos_operation *operation, enum ethos_op_to_scale op_to_scale)
{
   emit_ifm(subgraph, &operation->ifm);
   emit_ifm_precision(subgraph, &operation->ifm, op_to_scale, NPU_SET_IFM_PRECISION);
   EMIT0(NPU_SET_IFM_UPSCALE, operation->upscale);

   if (operation->type != ETHOS_OPERATION_TYPE_ELTWISE)
      emit_padding(subgraph, operation);

   emit_ofm(subgraph, &operation->ofm);

   emit_ofm_precision(subgraph, operation);

   if (operation->type != ETHOS_OPERATION_TYPE_ELTWISE)
      emit_kernel(subgraph, operation);

   if (operation->type == ETHOS_OPERATION_TYPE_CONVOLUTION) {
      emit_weights(subgraph, operation);
      emit_biases(subgraph, operation);
   }

   emit_activation(subgraph, operation);
   //  arch_block_config = get_arch_block_config(npu_op, block_traversal, arch)
   emit_block_config(subgraph, operation);
   emit_shram_registers(subgraph, operation);
}

static void
emit_convolution(struct ethos_subgraph *subgraph, struct ethos_operation *operation)
{
   fill_coefs(subgraph, operation);

   ethos_allocate_feature_map(subgraph, &operation->ifm);
   operation->ifm.tiles.height_0 = operation->ifm.shape.height;
   operation->ifm.tiles.height_1 = operation->ifm.shape.height;
   operation->ifm.tiles.width_0 = operation->ifm.shape.width;

   ethos_allocate_feature_map(subgraph, &operation->ofm);
   operation->ofm.tiles.height_0 = operation->ofm.shape.height;
   operation->ofm.tiles.height_1 = operation->ofm.shape.height;
   operation->ofm.tiles.width_0 = operation->ofm.shape.width;

   emit_common(subgraph, operation, false);

   EMIT0(NPU_SET_BLOCKDEP, 0x0);

   if (operation->conv.depthwise) {
      EMIT0(NPU_OP_DEPTHWISE, 0x0);
   } else {
      EMIT0(NPU_OP_CONV, 0x0);
   }
}

static unsigned
quantise_pooling_scale(unsigned nr_kernel_elements, unsigned rescale_bits, unsigned *out_shift)
{
   int k = 0;
   long long N = 0;

   frexp(nr_kernel_elements - 1, &k);
   N = 31 - rescale_bits;
   *out_shift = N + k;

   return ((1LL << (N + k)) + (1LL << k)) / nr_kernel_elements;
}

static unsigned
pooling_emit_ofm_scaling(
    double input1_scale,
    double output_scale,
    unsigned kernel_height,
    unsigned kernel_width,
    uint32_t *out_shift)
{
   double rescale = input1_scale / output_scale;
   unsigned rescale_bits = 0;
   unsigned scale;

   if (kernel_height == 1 && kernel_width == 1) {
      if (rescale > 1.0)
         rescale_bits = 32 - __builtin_clz(ceil(rescale)) + 1;
      else if (rescale < 1.0)
         rescale_bits = -(32 - __builtin_clz(ceil(1 / rescale))) - 1;
   }
   scale = quantise_pooling_scale(kernel_height * kernel_width, rescale_bits, out_shift);
   scale = ceil(scale * rescale);
   return scale;
}

static void
emit_pooling(struct ethos_subgraph *subgraph, struct ethos_operation *operation)
{
   unsigned scale;
   unsigned scale_shift;

   emit_common(subgraph, operation, false);

   if (operation->pooling.avg) {
      scale = pooling_emit_ofm_scaling(
         operation->ifm.scale,
         operation->ofm.scale,
         operation->kernel.height,
         operation->kernel.width,
         &scale_shift);

      EMIT1(NPU_SET_OFM_SCALE, scale_shift, scale);
   }

   EMIT0(NPU_SET_BLOCKDEP, 0x0);
   EMIT0(NPU_OP_POOL, operation->pooling.avg);
}

static void
emit_ifm2(struct ethos_subgraph *subgraph, struct ethos_operation *operation, bool has_scalar)
{
   if (!has_scalar) {
      EMIT0(NPU_SET_IFM2_REGION, IO_REGION);
      emit_addresses(subgraph, &operation->ifm2, NPU_SET_IFM2_BASE0, NPU_SET_IFM2_BASE1, NPU_SET_IFM2_BASE2, NPU_SET_IFM2_BASE3);
      emit_tiles(subgraph, &operation->ifm2, NPU_SET_IFM2_HEIGHT0_M1, NPU_SET_IFM2_HEIGHT1_M1, NPU_SET_IFM2_WIDTH0_M1);
      emit_strides(subgraph, &operation->ifm2, NPU_SET_IFM2_STRIDE_C, NPU_SET_IFM2_STRIDE_Y, NPU_SET_IFM2_STRIDE_X);
   }
   EMIT0(NPU_SET_IFM2_ZERO_POINT, operation->ifm2.zero_point);
}

static void
emit_ifm2_broadcast(struct ethos_subgraph *subgraph, struct ethos_operation *operation)
{
   unsigned ifm2_broadcast = 0;

   EMIT0(NPU_SET_IFM2_BROADCAST, ifm2_broadcast);
}

/*
def generate_scaling_for_elementwise(emit: CommandStreamEmitter, npu_op: NpuElementWiseOperation) -> int:
        input_scale = npu_op.ifm.quantization.scale_f32 if npu_op.ifm.quantization else None
        input2_scale = npu_op.ifm2.quantization.scale_f32 if npu_op.ifm2.quantization else None
        output_scale = npu_op.ofm.quantization.scale_f32 if npu_op.ofm.quantization else None

        if npu_op.activation is not None and npu_op.activation.op_type in (
            NpuActivationOp.SIGMOID,
            NpuActivationOp.TANH,
        ):
            output_scale = 1 / 0x3000

        if npu_op.sub_op_type == NpuElementWiseOp.MUL:
            if npu_op.rescale:
                ofm_scale, shift = npu_op.rescale
            elif None in (input_scale, input2_scale, output_scale):
                ofm_scale = 1
                shift = 0
            else:
                ofm_scale, shift = scaling.elementwise_mul_scale(input_scale, input2_scale, output_scale)
        else:  # Add/Sub
            # Default operand scaling is no scaling
            opa_scale = opb_scale = 1
            opa_shift = 0
            bitdepth = npu_op.ifm.data_type.size_in_bits()
            use_advanced_scaling = False
            if npu_op.rescale is not None:
                # Explicit ofm scaling
                ofm_scale, shift = npu_op.rescale
            elif None in (input_scale, input2_scale, output_scale):
                # No ofm scaling
                ofm_scale = 1
                shift = 0
            elif input_scale == input2_scale and bitdepth == 16:
                # int16 same scaling
                opa_scale, opb_scale, ofm_scale, shift = scaling.simplified_elementwise_add_sub_scale(
                    input_scale, input2_scale, output_scale
                )
                # align the double rounding with that of advanced scaling
                opa_scale //= 2
                opb_scale //= 2
                shift -= 1
                opa_shift = 0  # Unused for this case
            elif input_scale == input2_scale:
                # Same scaling
                opa_scale, opb_scale, ofm_scale, shift = scaling.simplified_elementwise_add_sub_scale(
                    input_scale, input2_scale, output_scale
                )
                opa_shift = 0  # Unused for this case
                # For 8 bit we can't guarantee double rounding with simplified scaling will always be
                # the same as with advanced scaling due to different shifts. When the ofm scale fulfils
                # the following we know that double rounding will have no effect for advanced scaling
                # no matter the input, so we can safely use simplified scaling with double rounding disabled.
                use_advanced_scaling = int(ofm_scale) & 0xFFF != 0
            else:
                use_advanced_scaling = True
            if use_advanced_scaling:
                # Use advanced implementation only when input/output scales differ,
                # or when we can't guarantee the absence of rounding errors
                (
                    opa_scale,
                    opa_shift,
                    ofm_scale,
                    shift,
                    op_to_scale,
                ) = scaling.advanced_elementwise_add_sub_scale(input_scale, input2_scale, output_scale, bitdepth)
                opb_scale = 0  # Unused for this case
                if npu_op.reversed_operands:
                    # If the operand order is reversed we also have to swap which operand is scaled
                    if op_to_scale == scaling.OperandToScale.OPa:
                        op_to_scale = scaling.OperandToScale.OPb
                    else:
                        op_to_scale = scaling.OperandToScale.OPa
            emit.cmd1_with_offset(cmd1.NPU_SET_OPA_SCALE, opa_scale, opa_shift)
            emit.cmd1_with_offset(cmd1.NPU_SET_OPB_SCALE, opb_scale)
*/


static void
simplified_elementwise_add_sub_scale(
    double input1_scale,
    double input2_scale,
    double output_scale,
    uint32_t input_shift,
    double *out_input1_rescale,
    double *out_input2_rescale,
    uint32_t *out_out_scale,
    uint32_t *out_out_shift)
{
   double max_input_scale = MAX2(input1_scale, input2_scale);
   double input_shift_val = (double)(1LL << input_shift); /* Use 1LL for large shifts */

   *out_input1_rescale = input1_scale * input_shift_val / (2.0 * max_input_scale);
   *out_input2_rescale = input2_scale * input_shift_val / (2.0 * max_input_scale);

   /*
    * Be careful with division by zero or very small output_scale if output_scale
    * can be zero or close to zero.
    */
   double output_rescale_val;
   if (output_scale == 0.0) {
       /* Handle error or return specific value */
       output_rescale_val = 0.0; /* Or INFINITY, depending on desired behavior */
   } else {
       output_rescale_val = (2.0 * max_input_scale) / (output_scale * input_shift_val);
   }

   *out_out_scale = ethos_quantize_scale(output_rescale_val, out_out_shift);
}

static enum ethos_op_to_scale
eltwise_emit_ofm_scaling(struct ethos_subgraph *subgraph, struct ethos_operation *operation)
{
   double max_input_scale = MAX2(operation->ifm.scale, operation->ifm2.scale);
   double min_input_scale = MIN2(operation->ifm.scale, operation->ifm2.scale);
   unsigned bitdepth = 8;
   uint32_t input_shift = (bitdepth == 8) ? 20 : 15;
   double input1_rescale_tmp;
   double input2_rescale_tmp;
   unsigned ofm_scale, ofm_shift;
   unsigned opa_scale, opa_shift;

   simplified_elementwise_add_sub_scale(
       min_input_scale, max_input_scale, operation->ofm.scale, input_shift,
       &input1_rescale_tmp, &input2_rescale_tmp,
       &ofm_scale, &ofm_shift);

   opa_scale = ethos_quantize_scale(input1_rescale_tmp, &opa_shift);

   EMIT1(NPU_SET_OPA_SCALE, opa_shift, opa_scale);
   EMIT1(NPU_SET_OPB_SCALE, 0x0, 0x0);
   EMIT1(NPU_SET_OFM_SCALE, ofm_shift, ofm_scale);

   if (operation->ifm.scale < operation->ifm2.scale)
      return OP_A;
   else
      return OP_B;
}

static void
emit_eltwise(struct ethos_subgraph *subgraph, struct ethos_operation *operation)
{
   bool has_scalar = false; //operation.ifm2_scalar;
   bool use_global_scale = true;
   enum ethos_op_to_scale op_to_scale = OP_NONE;

   op_to_scale = eltwise_emit_ofm_scaling(subgraph, operation);

   emit_common(subgraph, operation, op_to_scale);

   emit_ifm2(subgraph, operation, has_scalar);
   emit_ifm_precision(subgraph, &operation->ifm2, OP_NONE, NPU_SET_IFM2_PRECISION);
   emit_ifm2_broadcast(subgraph, operation);
   if (has_scalar) {
      unsigned quantized_scalar = 0x0; //ethos_quantize_scalar(operation->ifm2_scalar, operation->ifm2.scale);
      EMIT0(NPU_SET_IFM2_SCALAR, quantized_scalar);
   }

   EMIT0(NPU_SET_BLOCKDEP, 0x0);
   EMIT0(NPU_OP_ELEMENTWISE, 0x1);
}

static void
emit_dma(struct ethos_subgraph *subgraph, struct ethos_operation *operation)
{
   emit_common(subgraph, operation, false);
}

void
ethos_emit_cmdstream(struct ethos_subgraph *subgraph)
{
   subgraph->cmdstream_used = 32;
   subgraph->cmdstream = calloc(subgraph->cmdstream_used, sizeof(*subgraph->cmdstream));
   subgraph->cursor = subgraph->cmdstream;

   /* Compile */

   EMIT0(NPU_SET_PARALLEL_MODE, 0x0);

   util_dynarray_foreach (&subgraph->operations, struct ethos_operation, operation) {
      switch (operation->type) {
      case ETHOS_OPERATION_TYPE_CONVOLUTION:
         emit_convolution(subgraph, operation);
         break;
      case ETHOS_OPERATION_TYPE_POOLING:
         emit_pooling(subgraph, operation);
         break;
      case ETHOS_OPERATION_TYPE_ELTWISE:
         emit_eltwise(subgraph, operation);
         break;
      case ETHOS_OPERATION_TYPE_DMA:
         emit_dma(subgraph, operation);
         break;
      }
   }

   EMIT0(NPU_OP_STOP, 0xffff);
}
