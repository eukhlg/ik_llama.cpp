//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
#include "ggml-instrumentation.h"

#include <time.h>

#ifdef _MSC_VER
#define INSTR_THREAD_LOCAL __declspec(thread)
#else
#define INSTR_THREAD_LOCAL _Thread_local
#endif

int64_t ggml_time_ns(void) {
#if defined(__linux__)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec*1000000000 + ts.tv_nsec;
#else
    return ggml_time_us()*1000;
#endif
}

// ---------------------------------------------------------------------------------------------------- time per node

static INSTR_THREAD_LOCAL struct ggml_compute_profile * tl_profile = NULL;

void ggml_set_compute_profile(struct ggml_compute_profile * profile) {
    tl_profile = profile;
}

void ggml_instr_prepared(int ith) {
    if (ith == 0 && tl_profile) tl_profile->t_prepared = ggml_time_ns();
}

static int64_t node_macs(const struct ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:        return node->src[0]->ne[0]*ggml_nelements(node);
        case GGML_OP_FUSED_UP_GATE:
        case GGML_OP_MOE_FUSED_UP_GATE: return node->src[0]->ne[0]*ggml_nelements(node)*2;
        default:                        return 0;
    }
}

// ----------------------------------------------------------------------------------------- hooks of ggml_graph_compute

void ggml_instr_worker_begin(struct ggml_instr_worker * w, const struct ggml_cgraph * cgraph, int ith) {
    GGML_UNUSED(cgraph);
    w->profile = ith == 0 ? tl_profile : NULL;
    w->t_node  = w->profile ? ggml_time_ns() : 0;
}

void ggml_instr_node_begin(struct ggml_instr_worker * w, int node_n) {
    w->node_first = node_n;
    if (w->profile) w->profile->t_prepared = 0;
}

void ggml_instr_node_computed(struct ggml_instr_worker * w) {
    if (w->profile) w->t_work = ggml_time_ns();
}

void ggml_instr_node_end(struct ggml_instr_worker * w, const struct ggml_cgraph * cgraph, int node_n) {
    struct ggml_compute_profile * p = w->profile;
    if (!p) return;
    const int64_t t_done = ggml_time_ns();
    if (p->n < p->capacity) {
        struct ggml_node_time * e = &p->entries[p->n++];
        e->node    = cgraph->nodes[w->node_first];
        e->macs    = 0;
        e->prep_ns = p->t_prepared ? p->t_prepared - w->t_node : 0;
        e->work_ns = w->t_work - w->t_node;
        e->wait_ns = t_done - w->t_work;
        for (int i = w->node_first; i <= node_n; ++i) e->macs += node_macs(cgraph->nodes[i]);
    }
    w->t_node = t_done;
}
