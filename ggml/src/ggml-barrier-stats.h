//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
#pragma once

// How long the workers compute and wait, per barrier. Built with -DGGML_INSTRUMENTATION=ON. Works with every barrier and
// NUMA mode, for graphs of up to 32 tokens. One graph is recorded at a time: others that run meanwhile are only counted.
// GGML_NUMA_BARRIER_STATS=N:   report every N graphs, by operation and by worker. req: after every request of the server.
// GGML_NUMA_BARRIER_TRACE=N:   with it, also by tensor shape and by NUMA node, from every N-th graph.
// Do not combine them with LLAMA_DECODE_PROFILE: each one would measure the other.

#ifdef GGML_INSTRUMENTATION

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// around the threads of a graph, by the calling thread
void ggml_barrier_stats_graph_begin(const struct ggml_cgraph * cgraph);
void ggml_barrier_stats_graph_end  (const struct ggml_cgraph * cgraph, int n_threads);
// by every worker. node: the NUMA node of the worker, -1: where it runs
void ggml_barrier_stats_worker_begin(const struct ggml_cgraph * cgraph, int ith, int node);
void ggml_barrier_stats_worker_end(int ith);
void ggml_barrier_stats_node(int node_n);
bool ggml_barrier_stats_arrive(void); // false: not recorded, do not call leave
void ggml_barrier_stats_leader(void); // of its node, when all nodes have arrived
void ggml_barrier_stats_leave(void);

// GGML_NUMA_BARRIER_STATS=req, otherwise the last two do nothing
GGML_API bool ggml_barrier_stats_per_request(void);
GGML_API void ggml_barrier_stats_reset(void);
GGML_API void ggml_barrier_stats_print(void); // and reset

#ifdef __cplusplus
}
#endif

#endif // GGML_INSTRUMENTATION
