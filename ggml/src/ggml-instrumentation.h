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

// ---- where the time of an evaluation goes
// Worker 0 of a team notes two times per node: its own part is done, and the last worker is done. Together they are the
// wall time of the node. Usually there is one team, the one of the thread that evaluates the graph. With --numa tp every
// rank has its own, and the ranks work at the same time.
enum ggml_time_kind {
    GGML_TIME_NODE,
    GGML_TIME_ENTER,  // start of ggml_graph_compute until all threads have started and worker 0 is pinned
    GGML_TIME_EXIT,   // last node until all threads have ended
    GGML_TIME_REDUCE, // --numa tp: the ranks add their partial results
    GGML_TIME_COPY,   // copy the inputs of a split
    GGML_TIME_SYNC,   // --numa tp: from the arrival of a rank at a meeting point until it continues
};

struct ggml_node_time {
    const struct ggml_tensor * node; // the first one if several were computed together. NULL: see `kind`
    int     kind;    // enum ggml_time_kind
    int64_t t_start;
    int64_t macs;    // multiplications with weights
    int64_t prep_ns; // part of work_ns: matrix multiplications convert the activations and group the experts first
    int64_t work_ns; // worker 0
    int64_t wait_ns; // worker 0 waits for the others
};

#define GGML_INSTR_MAX_TEAMS 8

struct ggml_team_times {
    struct ggml_node_time * entries; // in the order of time
    int n;
    int capacity; // further entries are not recorded
    int64_t t_prepared;
    int64_t t_last; // end of the last entry
};

// Record the evaluations from now on: those of the calling thread as team 0, and those of any other thread as the next
// team, so only one evaluation at a time makes sense. False if there is a recording already.
GGML_API bool ggml_instr_record_begin(void);
// Stop, and return the number of teams. Their times stay valid until the next recording.
GGML_API int  ggml_instr_record_end(void);
GGML_API const struct ggml_team_times * ggml_instr_record_team(int team);

// Time of something that is not a node, on worker 0 of a team
int64_t ggml_instr_time_begin(void); // 0: not recording
void    ggml_instr_time_end(int kind, int64_t t_start);

// ---- hooks of ggml_graph_compute
struct ggml_instr_worker {
    struct ggml_team_times * team; // worker 0 only, NULL: off
    int     node_first;
    int64_t t_node, t_work;
};
void ggml_instr_graph_begin  (void);
void ggml_instr_graph_end    (void);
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

// ggml_instr_time_begin and _end for the rest of a scope
struct ggml_instr_scope {
    explicit ggml_instr_scope(int kind) : kind(kind), t_start(ggml_instr_time_begin()) {}
    ~ggml_instr_scope() { ggml_instr_time_end(kind, t_start); }
    ggml_instr_scope(const ggml_instr_scope &) = delete;
    ggml_instr_scope & operator=(const ggml_instr_scope &) = delete;
private:
    const int     kind;
    const int64_t t_start;
};
#endif

#endif // GGML_INSTRUMENTATION
