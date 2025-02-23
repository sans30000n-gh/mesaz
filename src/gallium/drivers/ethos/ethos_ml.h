/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#ifndef ETHOS_ML_H
#define ETHOS_ML_H

#include <util/u_dynarray.h>

#include "ethos_device.h"

#define COEFS_REGION 0
#define IO_REGION 1
#define SCRATCH_REGION 2

struct ethos_block {
   unsigned width;
   unsigned height;
   unsigned depth;
};

extern struct ethos_block IFM_UBLOCK;
extern struct ethos_block OFM_UBLOCK;
extern struct ethos_block OFM_BLOCK_CONFIG;

enum ethos_operation_type {
   ETHOS_OPERATION_TYPE_CONVOLUTION,
   ETHOS_OPERATION_TYPE_POOLING,
   ETHOS_OPERATION_TYPE_ELTWISE,
   ETHOS_OPERATION_TYPE_DMA,
};

struct ethos_tile_box {
   unsigned height_0;  /* The height of tile 0 */
   unsigned height_1;  /* The height of tile 1, 0 if unused */
   unsigned width_0;   /* The width of tile 0, and tile 2 (if used) */
   unsigned addresses[4]; /* A list of 4 addresses, set unused addresses to 0 */
};

enum ethos_layout {
   ETHOS_LAYOUT_NHWC,
   ETHOS_LAYOUT_NHCWB16,
};

enum ethos_rounding_mode {
   ETHOS_ROUNDING_DOUBLE = 0,
   ETHOS_ROUNDING_TRUNCATE,
   ETHOS_ROUNDING_NATURAL,
};
struct ethos_feature_map {
   unsigned tensor_idx;
   struct ethos_block shape;
   bool is_signed;
   struct ethos_tile_box tiles;
   unsigned zero_point;
   float scale;
};

struct ethos_kernel {
   unsigned height;
   unsigned width;
   unsigned stride_y;
   unsigned stride_x;
   unsigned dilation_y;
   unsigned dilation_x;
   bool depthwise;
   bool is_signed;
   unsigned zero_point;
   float scale;
};

struct ethos_padding {
   unsigned top;
   unsigned left;
   unsigned bottom;
   unsigned right;
};

struct ethos_address_range {
   unsigned region;
   unsigned address;
   long size;
};

struct ethos_operation {
   enum ethos_operation_type type;

   union {
      struct {
         struct pipe_resource *weight_tensor;
         struct pipe_resource *bias_tensor;
         struct ethos_address_range weights[4];
         struct ethos_address_range scales[4];
         bool part_kernel_first;
         bool depthwise;
      } conv;

      struct {
         bool avg; /* true for avg, false for max */
      } pooling;
   };

   struct ethos_feature_map ifm;
   struct ethos_feature_map ifm2;
   struct ethos_feature_map ofm;

   struct ethos_kernel kernel;
   struct ethos_padding pad;
   bool upscale;
   enum ethos_rounding_mode round_mode;
};

struct ethos_tensor {
   unsigned index;
   unsigned offset;
   unsigned size;
   struct ethos_block shape;
   enum ethos_layout layout;
};

struct ethos_subgraph {
   struct pipe_ml_subgraph base;

   struct util_dynarray operations; /* ethos_operation */
   struct util_dynarray tensors;    /* ethos_tensor* */

   unsigned cmdstream_used;
   uint32_t *cmdstream;
   uint32_t *cursor;
   uint32_t cmdstream_bo;

   struct pipe_resource *io_rsrc;
   unsigned io_used;

   uint8_t *coefs;
   struct pipe_resource *coefs_rsrc;
   unsigned coefs_used;
};

bool
ethos_ml_operation_supported(struct pipe_context *pcontext, const struct pipe_ml_operation *operation);

struct pipe_ml_subgraph *
ethos_ml_subgraph_create(struct pipe_context *pcontext,
                       const struct pipe_ml_operation *poperations,
                       unsigned count);

void ethos_ml_subgraph_invoke(struct pipe_context *pcontext,
                            struct pipe_ml_subgraph *psubgraph,
                            unsigned inputs_count, unsigned input_idxs[],
                            void *inputs[], bool is_signed[]);

void ethos_ml_subgraph_read_outputs(struct pipe_context *pcontext,
                                  struct pipe_ml_subgraph *psubgraph,
                                  unsigned outputs_count,
                                  unsigned output_idxs[], void *outputs[],
                                  bool is_signed[]);

void ethos_ml_subgraph_destroy(struct pipe_context *context,
                             struct pipe_ml_subgraph *psubgraph);

void ethos_allocate_feature_map(struct ethos_subgraph *subgraph, struct ethos_feature_map *feature_map);

void ethos_register_tensor(struct ethos_subgraph *subgraph, const struct pipe_tensor *ptensor);

struct ethos_tensor *ethos_find_tensor(struct ethos_subgraph *subgraph, unsigned tensor_idx);

void ethos_dump_buffer(const uint8_t *ptr, char *name, int operation_nr,
                       int suboperation_nr, int offset, unsigned size);

int ethos_round_up_to_multiple(int a, int b);

int ethos_round_up_divide(int a, int b);

int ethos_quantize_scale(double scale, uint32_t *shift);

void ethos_calc_shram_layout(unsigned *ifm_ib_end, unsigned *ab_start);

#endif /* ETHOS_ML_H */
