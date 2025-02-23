/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#include "ethos_device.h"
#include "ethos_ml.h"

#include "drm-uapi/ethos_accel.h"

#include <xf86drm.h>
#include "util/os_mman.h"
#include "util/ralloc.h"
#include "util/u_inlines.h"
#include "util/u_surface.h"
#include "util/u_transfer.h"

static const struct debug_named_value ethos_debug_options[] = {
   {"dbg_msgs", ETHOS_DBG_MSGS, "Print debug messages"},
   {"dump_bos", ETHOS_DBG_DUMP_BOS, "Dump buffers for analysis"},
   {"zero_bos", ETHOS_DBG_ZERO, "Zero buffers for debugging"},
   {"enable_nhcwb16", ETHOS_DBG_ENABLE_NHCWB16, "Enable NHCWB16"},
   DEBUG_NAMED_VALUE_END};

DEBUG_GET_ONCE_FLAGS_OPTION(ethos_debug, "ETHOS_DEBUG", ethos_debug_options, 0)
int ethos_debug = 0;

static void
ethos_destroy_screen(struct pipe_screen *pscreen)
{
   struct ethos_screen *screen = ethos_screen(pscreen);

   if (screen->ro)
      screen->ro->destroy(screen->ro);

   ralloc_free(screen);
}

static void
ethos_destroy_context(struct pipe_context *pctx)
{
   struct ethos_context *ctx = ethos_context(pctx);

   ralloc_free(ctx);
}

static void *
ethos_buffer_map(struct pipe_context *pctx,
               struct pipe_resource *prsc, unsigned level,
               unsigned usage, const struct pipe_box *box,
               struct pipe_transfer **out_transfer)
{
   struct ethos_screen *screen = ethos_screen(pctx->screen);
   struct ethos_resource *rsc = ethos_resource(prsc);
   struct drm_ethos_bo_wait bo_wait = {0};
   struct drm_ethos_bo_mmap_offset bo_mmap_offset = {0};
   int ret;

   assert(level == 0);
   assert(prsc->target == PIPE_BUFFER);
   assert(box->y == 0);
   assert(box->z == 0);
   assert(box->height == 1);
   assert(box->depth == 1);

   struct pipe_transfer *transfer = rzalloc(NULL, struct pipe_transfer);
   transfer->level = level;
   transfer->usage = usage;
   transfer->box = *box;

   pipe_resource_reference(&transfer->resource, prsc);

   bo_wait.handle = rsc->handle;
   bo_wait.timeout_ns = INT64_MAX;

   ret = drmIoctl(screen->fd, DRM_IOCTL_ETHOS_BO_WAIT, &bo_wait);
   assert(ret != -1);

   bo_mmap_offset.handle = rsc->handle;
   ret = drmIoctl(screen->fd, DRM_IOCTL_ETHOS_BO_MMAP_OFFSET, &bo_mmap_offset);
   DBG("DRM_IOCTL_ETHOS_BO_MMAP_OFFSET %d %d arg.offset %llx\n", ret, errno, bo_mmap_offset.offset);
   assert(ret != -1);

   uint8_t *map = os_mmap(NULL, prsc->width0, PROT_READ | PROT_WRITE, MAP_SHARED,
                          screen->fd, bo_mmap_offset.offset);
   assert(map != MAP_FAILED);

   *out_transfer = transfer;

   return map + box->x;
}

static void
ethos_buffer_unmap(struct pipe_context *pctx,
                 struct pipe_transfer *transfer)
{
   // struct ethos_screen *screen = ethos_screen(pctx->screen);
   // struct ethos_resource *rsrc = ethos_resource(transfer->resource);
   // struct drm_ethos_fini_bo arg = {0};
   // int ret;

   // arg.handle = rsrc->handle;

   // if (transfer->usage == PIPE_MAP_WRITE) {
   //    ret = drmIoctl(screen->fd, DRM_IOCTL_ETHOS_FINI_BO, &arg);
   //    assert(ret >= 0);
   // }

   // pipe_resource_reference(&transfer->resource, NULL);
   // ralloc_free(transfer);
}

static struct pipe_context *
ethos_create_context(struct pipe_screen *screen,
                   void *priv, unsigned flags)
{
   struct ethos_context *ctx = rzalloc(NULL, struct ethos_context);
   struct pipe_context *pctx = &ctx->base;

   DBG("*** %s: %d\n", __func__, 1);

   if (!ctx)
      return NULL;

   pctx->screen = screen;
   pctx->priv = priv;

   pctx->destroy = ethos_destroy_context;

   pctx->buffer_map = ethos_buffer_map;
   pctx->buffer_unmap = ethos_buffer_unmap;
   pctx->resource_copy_region = util_resource_copy_region;
   pctx->buffer_subdata = u_default_buffer_subdata;
   pctx->clear_buffer = u_default_clear_buffer;

   pctx->ml_operation_supported = ethos_ml_operation_supported;
   pctx->ml_subgraph_create = ethos_ml_subgraph_create;
   pctx->ml_subgraph_invoke = ethos_ml_subgraph_invoke;
   pctx->ml_subgraph_read_output = ethos_ml_subgraph_read_outputs;
   pctx->ml_subgraph_destroy = ethos_ml_subgraph_destroy;

   return pctx;
}

static struct pipe_resource *
ethos_resource_create(struct pipe_screen *pscreen,
                    const struct pipe_resource *templat)
{
   struct ethos_screen *screen = ethos_screen(pscreen);
   struct drm_ethos_bo_create arg = {0};
   struct ethos_resource *rsc;
   int ret;

   assert(templat->target == PIPE_BUFFER);
   assert(templat->height0 == 1);
   assert(templat->depth0 == 1);
   assert(templat->array_size == 1);

   rsc = rzalloc(NULL, struct ethos_resource);
   if (!rsc)
      return NULL;

   rsc->base = *templat;
   rsc->base.screen = pscreen;
   rsc->base.nr_samples = templat->nr_samples;
   pipe_reference_init(&rsc->base.reference, 1);

   rsc->bo_size = templat->width0;

   arg.size = templat->width0;

   ret = drmIoctl(screen->fd, DRM_IOCTL_ETHOS_BO_CREATE, &arg);
   DBG("DRM_IOCTL_ETHOS_BO_CREATE %d %d\n", ret, errno);
   if (ret < 0)
      goto free_rsc;

   rsc->handle = arg.handle;
   //rsc->phys_addr = arg.;
   //rsc->fake_offset = arg.offset;

   // if (DBG_ENABLED(ETHOS_DBG_ZERO)) {
   //    void *map = os_mmap(NULL, arg.size, PROT_READ | PROT_WRITE, MAP_SHARED,
   //                        screen->fd, rsc->fake_offset);
   //    memset(map, 0, arg.size);
   // }

   return &rsc->base;

free_rsc:
   ralloc_free(rsc);
   return NULL;
}

static void
ethos_resource_destroy(struct pipe_screen *pscreen,
                     struct pipe_resource *prsc)
{
   struct ethos_resource *rsc = ethos_resource(prsc);
   struct ethos_screen *screen = ethos_screen(pscreen);
   struct drm_gem_close arg = {0};
   int ret;

   arg.handle = rsc->handle;

   ret = drmIoctl(screen->fd, DRM_IOCTL_GEM_CLOSE, &arg);
   assert(ret >= 0);

   ralloc_free(rsc);
}

static int
ethos_screen_get_fd(struct pipe_screen *pscreen)
{
   return ethos_screen(pscreen)->fd;
}

struct pipe_screen *
ethos_screen_create(int fd,
                  const struct pipe_screen_config *config,
                  struct renderonly *ro)
{
   struct ethos_screen *ethos_screen;
   struct pipe_screen *screen;

   ethos_screen = rzalloc(NULL, struct ethos_screen);
   if (!ethos_screen)
      return NULL;

   screen = &ethos_screen->pscreen;

   ethos_debug = debug_get_option_ethos_debug();

   ethos_screen->fd = fd;

   screen->get_screen_fd = ethos_screen_get_fd;
   screen->destroy = ethos_destroy_screen;
   screen->context_create = ethos_create_context;
   screen->resource_create = ethos_resource_create;
   screen->resource_destroy = ethos_resource_destroy;

   return screen;
}