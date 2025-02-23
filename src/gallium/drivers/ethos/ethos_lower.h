/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#ifndef ETHOS_LOWER_H
#define ETHOS_LOWER_H

#include "ethos_ml.h"

void
ethos_lower_graph(struct ethos_subgraph *subgraph,
                  const struct pipe_ml_operation *poperations, unsigned count);

#endif /* ETHOS_LOWER_H */
