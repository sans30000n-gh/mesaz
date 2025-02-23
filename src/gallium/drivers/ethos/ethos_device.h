/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "renderonly/renderonly.h"
#include "util/log.h"

#ifndef ETHOS_SCREEN_H
#define ETHOS_SCREEN_H

enum ethos_dbg {
   ETHOS_DBG_MSGS = BITFIELD_BIT(0),
   ETHOS_DBG_DUMP_BOS = BITFIELD_BIT(1),
   ETHOS_DBG_ZERO = BITFIELD_BIT(2),
   ETHOS_DBG_ENABLE_NHCWB16 = BITFIELD_BIT(3),
};

extern int ethos_debug;

#define DBG_ENABLED(flag) unlikely(ethos_debug &(flag))

#define DBG(fmt, ...)                                 \
   do {                                               \
      if (DBG_ENABLED(ETHOS_DBG_MSGS))               \
         mesa_logd("%s:%d: " fmt, __func__, __LINE__, \
                   ##__VA_ARGS__);                    \
   } while (0)

struct ethos_screen {
   struct pipe_screen pscreen;

   int fd;
   struct renderonly *ro;
};

static inline struct ethos_screen *
ethos_screen(struct pipe_screen *p)
{
   return (struct ethos_screen *)p;
}

struct ethos_context {
   struct pipe_context base;
};

static inline struct ethos_context *
ethos_context(struct pipe_context *pctx)
{
   return (struct ethos_context *)pctx;
}

struct ethos_resource {
   struct pipe_resource base;

   uint32_t handle;
   uint64_t phys_addr;
   uint64_t obj_addr;
   uint64_t bo_size;
};

static inline struct ethos_resource *
ethos_resource(struct pipe_resource *p)
{
   return (struct ethos_resource *)p;
}

struct pipe_screen *ethos_screen_create(int fd,
                                      const struct pipe_screen_config *config,
                                      struct renderonly *ro);

#endif /* ETHOS_SCREEN_H */
