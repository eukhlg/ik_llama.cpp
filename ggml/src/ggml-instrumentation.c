//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
#include "ggml-instrumentation.h"

#include <stdio.h>
#include <stdlib.h>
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

// ------------------------------------------------------------------------------------------------- graph statistics

void ggml_instr_graph_stats(const struct ggml_cgraph * cgraph) {
    static int enabled = -1;
    if (enabled < 0) {
        const char * e = getenv("GGML_GRAPH_STATS");
        enabled = e && atoi(e) != 0;
    }
    if (!enabled) return;
    static int seen[32];
    static int n_seen = 0;
    for (int i = 0; i < n_seen; ++i) if (seen[i] == cgraph->n_nodes) return;
    if (n_seen >= 32) return;
    seen[n_seen++] = cgraph->n_nodes;

    int op_count[GGML_OP_COUNT] = {0};
    int * pair = (int *) calloc((size_t) GGML_OP_COUNT * GGML_OP_COUNT, sizeof(int));
    int * pair_ex = (int *) malloc((size_t) GGML_OP_COUNT * GGML_OP_COUNT * sizeof(int));
    if (!pair || !pair_ex) { free(pair); free(pair_ex); return; }
    int n_compute = 0, prev = -1;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const struct ggml_tensor * t = cgraph->nodes[i];
        if (ggml_is_noop(t)) continue;
        ++n_compute;
        op_count[t->op]++;
        if (prev >= 0) {
            const int k = cgraph->nodes[prev]->op * GGML_OP_COUNT + t->op;
            if (pair[k]++ == 0) pair_ex[k] = i;
        }
        prev = i;
    }
    fprintf(stderr, "\n=== graph stats: %d nodes, %d compute nodes, first node '%s' ne1=%lld ===\n",
            cgraph->n_nodes, n_compute, cgraph->n_nodes ? cgraph->nodes[0]->name : "",
            cgraph->n_nodes ? (long long) cgraph->nodes[0]->ne[1] : 0LL);
    fprintf(stderr, "op counts:");
    for (int pass = 0; pass < GGML_OP_COUNT; ++pass) {
        int best = -1;
        for (int o = 0; o < GGML_OP_COUNT; ++o) if (op_count[o] > 0 && (best < 0 || op_count[o] > op_count[best])) best = o;
        if (best < 0) break;
        fprintf(stderr, "%s %s %d", pass % 6 ? "," : "\n ", ggml_op_name((enum ggml_op) best), op_count[best]);
        op_count[best] = 0;
    }
    fprintf(stderr, "\ntop consecutive op pairs (count  prev -> next  e.g. names):\n");
    for (int r = 0; r < 30; ++r) {
        int best = -1;
        for (int k = 0; k < GGML_OP_COUNT * GGML_OP_COUNT; ++k) if (pair[k] > 0 && (best < 0 || pair[k] > pair[best])) best = k;
        if (best < 0) break;
        const int i = pair_ex[best];
        int j = i - 1;
        while (j >= 0 && ggml_is_noop(cgraph->nodes[j])) --j;
        const struct ggml_tensor * a = j >= 0 ? cgraph->nodes[j] : NULL;
        const struct ggml_tensor * b = cgraph->nodes[i];
        fprintf(stderr, "  %5d  %-18s -> %-18s  %s [%lld,%lld] -> %s [%lld,%lld]\n", pair[best],
                ggml_op_name((enum ggml_op) (best / GGML_OP_COUNT)), ggml_op_name((enum ggml_op) (best % GGML_OP_COUNT)),
                a ? a->name : "?", a ? (long long) a->ne[0] : 0LL, a ? (long long) a->ne[1] : 0LL,
                b->name, (long long) b->ne[0], (long long) b->ne[1]);
        pair[best] = 0;
    }
    free(pair); free(pair_ex);
}

// ----------------------------------------------------------------------------------------- hooks of ggml_graph_compute

static void add_entry(struct ggml_compute_profile * p, int kind) {
    const int64_t t = ggml_time_ns();
    if (p->n < p->capacity) p->entries[p->n++] = (struct ggml_node_time) { .kind = kind, .work_ns = t - p->t_last };
    p->t_last = t;
}

void ggml_instr_graph_begin(void) {
    if (tl_profile) tl_profile->t_last = ggml_time_ns();
}

void ggml_instr_graph_end(void) {
    if (tl_profile) add_entry(tl_profile, GGML_TIME_EXIT);
}

void ggml_instr_worker_begin(struct ggml_instr_worker * w, const struct ggml_cgraph * cgraph, int ith) {
    GGML_UNUSED(cgraph);
    w->profile = ith == 0 ? tl_profile : NULL;
    if (w->profile) add_entry(w->profile, GGML_TIME_ENTER);
    w->t_node  = w->profile ? w->profile->t_last : 0;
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
        e->kind    = GGML_TIME_NODE;
        e->macs    = 0;
        e->prep_ns = p->t_prepared ? p->t_prepared - w->t_node : 0;
        e->work_ns = w->t_work - w->t_node;
        e->wait_ns = t_done - w->t_work;
        for (int i = w->node_first; i <= node_n; ++i) e->macs += node_macs(cgraph->nodes[i]);
    }
    w->t_node = p->t_last = t_done;
}
