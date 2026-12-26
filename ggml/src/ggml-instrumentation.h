//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
#pragma once

// Measurements for performance work. Built with -DGGML_INSTRUMENTATION=ON, otherwise the hooks are empty.
// Internal, not part of the installed API.

#ifndef GGML_INSTRUMENTATION
#define GGML_INSTR(...)
#else
#define GGML_INSTR(...) __VA_ARGS__

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

GGML_API int64_t ggml_time_ns(void);

// ---- time of every node of a CPU graph
// Worker 0, which is the calling thread, notes two times per node: its own part is done, and the last worker is done.
// Together they are the wall time of the node.
struct ggml_node_time {
    const struct ggml_tensor * node; // the first one if several were computed together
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

// Record the graphs that the calling thread computes from now on. NULL: stop.
GGML_API void ggml_set_compute_profile(struct ggml_compute_profile * profile);

// ---- hooks of ggml_graph_compute
struct ggml_instr_worker {
    struct ggml_compute_profile * profile; // worker 0 only, NULL: off
    int     node_first;
    int64_t t_node, t_work;
};
void ggml_instr_worker_begin (struct ggml_instr_worker * w, const struct ggml_cgraph * cgraph, int ith);
void ggml_instr_node_begin   (struct ggml_instr_worker * w, int node_n);
void ggml_instr_node_computed(struct ggml_instr_worker * w);
void ggml_instr_node_end     (struct ggml_instr_worker * w, const struct ggml_cgraph * cgraph, int node_n);
// a matrix multiplication has converted the activations, all workers are here
void ggml_instr_prepared(int ith);

// GGML_GRAPH_STATS=1: once per graph size, the number of nodes per operation and the most frequent pairs of
// consecutive operations
void ggml_instr_graph_stats(const struct ggml_cgraph * cgraph);

#ifdef __cplusplus
}
#endif

#endif // GGML_INSTRUMENTATION
