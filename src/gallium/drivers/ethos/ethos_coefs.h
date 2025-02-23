/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#ifndef ETHOS_COEFS_H
#define ETHOS_COEFS_H

#include "ethos_ml.h"

void
fill_coefs(struct ethos_subgraph *subgraph,
           struct ethos_operation *operation);

#endif /* ETHOS_COEFS_H */
