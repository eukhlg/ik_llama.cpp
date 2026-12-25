//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
#pragma once

// Time of every node of a CPU graph. Internal, not part of the installed API.
//
// Worker 0 of the team, which is the calling thread, notes two times per node: until its own part is done, and until
// the last worker is done. Together they are the wall time of the node. Nothing else changes: same graph, same
// barriers. Without a profile the cost is one branch per node.

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_node_time {
    const struct ggml_tensor * node; // the first one if several were computed together. NULL: `kind` tells what it was
    int     kind;
    int64_t macs;    // multiplications with weights
    int64_t prep_ns; // part of work_ns: matrix multiplications convert the activations and group the experts first
    int64_t work_ns; // worker 0
    int64_t wait_ns; // worker 0 waits for the others
};

struct ggml_compute_profile {
    struct ggml_node_time * entries;
    int n;
    int capacity; // further nodes are not recorded
    int64_t t_prepared;
};

GGML_API int64_t ggml_time_ns(void);
// Record the graphs that the calling thread computes from now on. NULL: stop.
GGML_API void ggml_set_compute_profile(struct ggml_compute_profile * profile);

#ifdef __cplusplus
}
#endif
