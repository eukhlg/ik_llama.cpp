//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
#ifndef _GNU_SOURCE
#define _GNU_SOURCE // sched_getcpu, getcpu
#endif

#include "ggml-barrier-stats.h"
#include "ggml-instrumentation.h"

#include <limits.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__gnu_linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if defined(__x86_64__)
#include <x86intrin.h>
#endif

// Every worker writes one record per barrier to a buffer of its own, nothing shared is touched. After the graph, the
// calling thread puts the records of a barrier side by side. The report has per barrier
//   compute   = arrival - previous exit       (the worker's share of the operation)
//   imbalance = last arrival - own arrival    (waits for slower workers)
//   handoff   = own exit - last arrival       (cost of the barrier itself)

#define MAX_THREADS 512
#define MAX_NODES   8
#define MAX_RECORDS 16384 // barriers of a graph
#define TRACE_KEYS  1024
#define TRACE_TOP   64

struct barrier_rec {
    uint64_t exit_prev, arrive;
    uint64_t released; // node leader of the NUMA barrier: all nodes are here; everyone else: = leave
    uint64_t leave;
    int32_t  node_n;   // graph node being computed, the first one if several are computed together
    int16_t  bid;      // number of the barrier within it
    int16_t  leader;
};

struct barrier_op { // per operation
    uint64_t n, passes; // passes: summed over the workers
    uint64_t compute, imbalance, handoff;
    uint64_t last_node[MAX_NODES];
};

// ---- of the current report
static struct {
    int64_t  graphs, t0_us;
    uint64_t mismatch, overflow, agg_ticks;
    int      n_threads, n_threads_min;
    struct barrier_op op[GGML_OP_COUNT];
    uint64_t thr_last[MAX_THREADS], thr_wait[MAX_THREADS], thr_work[MAX_THREADS], barriers;
} g_stats;

static atomic_int  g_every = -1;       // -1: not read yet, 0: off, INT_MAX: when asked for
static int         g_trace_every = 0;  // 0: off
static uint64_t    g_trace_seq = 0;
static double      g_ticks_per_us = 1.0;
static atomic_llong g_overlap = 0;     // graphs computed while another one was recorded

static atomic_flag g_in_use = ATOMIC_FLAG_INIT;
static _Atomic(const struct ggml_cgraph *) g_graph = NULL; // is recorded now

// ---- of a worker, written by it
static struct barrier_rec * g_rec[MAX_THREADS];
static int g_n[MAX_THREADS], g_node[MAX_THREADS];

static _Thread_local struct barrier_rec * tl_rec = NULL; // NULL: this graph is not recorded
static _Thread_local int      tl_n = 0, tl_node_n = 0, tl_bid = 0;
static _Thread_local uint64_t tl_exit = 0;

static inline uint64_t ticks(void) {
#if defined(__x86_64__)
    return __rdtsc();
#else
    return (uint64_t) ggml_time_ns();
#endif
}

static double ms_of(uint64_t t) { return t/g_ticks_per_us/1000.0; }

static int current_node(void) {
#if defined(__gnu_linux__)
    unsigned cpu, node;
    if (syscall(SYS_getcpu, &cpu, &node, NULL) == 0) return node < MAX_NODES ? (int) node : MAX_NODES - 1;
#endif
    return 0;
}


// ------------------------------------------------------------------------------------------------------------- trace

// one compute call: matrix multiplications with the same activations are computed together
struct trace_call {
    int32_t  chain;       // graph nodes
    int64_t  rows, bytes; // sum of ne[0] and of the bytes of src[0] over them
    uint64_t sig;         // hash of ne[0], src[0]->ne[0] and the type of src[0] of each one
};
struct trace_entry {
    int      used, op, bid, team, wtype;
    int64_t  ne[3], k;
    struct trace_call call;
    char     members[160];
    uint64_t n, completion, rel_spread, arr_spread, work_mean, work_max, wait_sum, late_rel;
    int64_t  late_work;
    uint32_t latest[TRACE_TOP], latest_node0;
};

// Several nodes: where the time between two barriers goes, and per layer how much of it is waiting for the other node
struct phase_seg { uint64_t segs, barriers, synced, indep, sync; };
struct phase_op  { uint64_t n, skew, sync, release; };
static struct {
    uint64_t graphs, dropped;
    struct trace_entry entry[TRACE_KEYS];
    uint64_t n, crit, skew, spread, sync, release;
    uint64_t last_node[MAX_NODES];
    struct phase_op  op[GGML_OP_COUNT];
    struct phase_seg seg[2]; // 0: whole layer, 1: FFN part of a layer
} g_trace;

static int32_t * g_segbuf = NULL; // segment of every graph node
static int       g_segcap = 0;

static struct trace_call trace_resolve(const struct ggml_cgraph * g, int first, int end) {
    struct trace_call c = { 0, 0, 0, 0xCBF29CE484222325ull };
    for (int j = first; j < end; ++j) {
        const struct ggml_tensor * t = g->nodes[j];
        if (ggml_is_noop(t)) continue;
        c.chain++;
        c.rows += t->ne[0];
        if (t->src[0]) c.bytes += (int64_t) ggml_nbytes(t->src[0]);
        const uint64_t v[3] = { (uint64_t) t->ne[0], t->src[0] ? (uint64_t) t->src[0]->ne[0] : 0, t->src[0] ? (uint64_t) t->src[0]->type + 1 : 0 };
        for (int i = 0; i < 3; ++i) { c.sig ^= v[i]; c.sig *= 0x100000001B3ull; }
    }
    return c;
}

static void trace_members(char * buf, size_t len, const struct ggml_cgraph * g, int first, int chain) {
    size_t o = 0;
    buf[0] = 0;
    for (int j = first, c = 0; j < g->n_nodes && c < chain && o < len; ++j) {
        const struct ggml_tensor * t = g->nodes[j];
        if (ggml_is_noop(t)) continue;
        const int w = snprintf(buf + o, len - o, "%s%lld:%lld:%s", c ? "+" : "", (long long) t->ne[0],
                t->src[0] ? (long long) t->src[0]->ne[0] : 0ll, t->src[0] ? ggml_type_name(t->src[0]->type) : "-");
        if (w < 0) break;
        o += (size_t) w;
        ++c;
    }
}

static struct trace_entry * trace_find(const struct ggml_cgraph * g, const struct barrier_rec * r, const struct trace_call * c, int team) {
    const struct ggml_tensor * t = g->nodes[r->node_n];
    const int     wtype = t->src[0] ? (int) t->src[0]->type : -1;
    const int64_t k     = t->src[0] ? t->src[0]->ne[0] : 0;
    const uint64_t v[7] = { (uint64_t) t->op, (uint64_t) t->ne[0], (uint64_t) t->ne[1], (uint64_t) t->ne[2], (uint64_t) r->bid, (uint64_t) team, c->sig };
    uint64_t h = 0xCBF29CE484222325ull;
    for (int i = 0; i < 7; ++i) { h ^= v[i]; h *= 0x100000001B3ull; }
    for (int probe = 0; probe < TRACE_KEYS; ++probe) {
        struct trace_entry * e = &g_trace.entry[(h + probe) % TRACE_KEYS];
        if (!e->used) {
            e->used = 1; e->op = t->op; e->bid = r->bid; e->team = team; e->wtype = wtype; e->k = k; e->call = *c;
            memcpy(e->ne, t->ne, sizeof(e->ne));
            trace_members(e->members, sizeof(e->members), g, r->node_n, c->chain);
            return e;
        }
        if (e->op == (int) t->op && e->bid == r->bid && e->team == team && e->wtype == wtype && e->k == k &&
            e->call.chain == c->chain && e->call.sig == c->sig && memcmp(e->ne, t->ne, sizeof(e->ne)) == 0) return e;
    }
    return NULL;
}

// "<name>-<layer>", or "<name>-<layer> (view)". -1: no layer
static int layer_of(const char * name) {
    const char * end = strchr(name, ' ');
    if (!end) end = name + strlen(name);
    const char * p = end;
    while (p > name && p[-1] >= '0' && p[-1] <= '9') --p;
    return p < end && end - p < 7 && p > name && p[-1] == '-' ? atoi(p) : -1;
}

// 2*layer, + 1 in the FFN part of the layer, which starts with its first ffn_* node. Nodes without a name belong to the
// layer before them; every other name without a layer (result_norm, ...) ends it. -1: outside of the layers.
static void find_segments(const struct ggml_cgraph * g) {
    if (g->n_nodes > g_segcap) {
        int32_t * p = (int32_t *) realloc(g_segbuf, (size_t) g->n_nodes*sizeof(int32_t));
        GGML_ASSERT(p);
        g_segbuf = p;
        g_segcap = g->n_nodes;
    }
    int layer = -1, ffn = 0;
    for (int j = 0; j < g->n_nodes; ++j) {
        const char * name = g->nodes[j]->name;
        const int il = layer_of(name);
        if (il >= 0) {
            if (il != layer) { layer = il; ffn = 0; }
            if (strncmp(name, "ffn_", 4) == 0) ffn = 1;
        } else if (name[0] && strncmp(name, "node_", 5) != 0) {
            layer = -1; ffn = 0;
        }
        g_segbuf[j] = layer < 0 ? -1 : 2*layer + ffn;
    }
}

struct seg_cur { // the segment being added up
    int      id, nb;
    uint64_t synced, sync, node_sum[MAX_NODES];
};

static void seg_flush(struct seg_cur * c, struct phase_seg * out) {
    if (c->id >= 0 && c->nb > 0) {
        uint64_t indep = 0;
        for (int k = 0; k < MAX_NODES; ++k) if (c->node_sum[k] > indep) indep = c->node_sum[k];
        out->segs++;
        out->barriers += (uint64_t) c->nb;
        out->synced   += c->synced;
        out->indep    += indep;
        out->sync     += c->sync;
    }
    memset(c, 0, sizeof(*c));
    c->id = -1;
}

static void trace_phases(int nth, int k, int op, int seg, struct seg_cur cur[2]) {
    struct { uint64_t start, first, last, lead, leave; int n, leaders; } nd[MAX_NODES];
    memset(nd, 0, sizeof(nd));
    for (int t = 0; t < nth; ++t) {
        const struct barrier_rec * r = &g_rec[t][k];
        const int j = g_node[t];
        if (!nd[j].n || r->exit_prev < nd[j].start) nd[j].start = r->exit_prev;
        if (!nd[j].n || r->arrive    < nd[j].first) nd[j].first = r->arrive;
        if (r->arrive > nd[j].last)  nd[j].last  = r->arrive;
        if (r->leader) { nd[j].leaders++; nd[j].lead = r->released; } else if (r->leave > nd[j].leave) nd[j].leave = r->leave;
        nd[j].n++;
    }
    int used = 0, last_node = 0, leaders = 1;
    uint64_t start = UINT64_MAX, last = 0, last_min = UINT64_MAX, lead = 0, release = 0, spread = 0;
    for (int j = 0; j < MAX_NODES; ++j) {
        if (!nd[j].n) continue;
        used++;
        if (nd[j].leaders != 1) leaders = 0;
        if (nd[j].start < start)    start = nd[j].start;
        if (nd[j].last > last)      { last = nd[j].last; last_node = j; }
        if (nd[j].last < last_min)  last_min = nd[j].last;
        if (nd[j].lead > lead)      lead = nd[j].lead;
        if (nd[j].leave > nd[j].lead && nd[j].leave - nd[j].lead > release) release = nd[j].leave - nd[j].lead;
        spread += nd[j].last - nd[j].first;
    }
    if (used < 2) return;
    if (!leaders) release = 0; // one barrier for all: no order between the nodes
    const uint64_t sync = leaders && lead > last ? lead - last : 0;
    g_trace.n++;
    g_trace.crit    += last - start;
    g_trace.skew    += last - last_min;
    g_trace.spread  += spread/(uint64_t) used;
    g_trace.sync    += sync;
    g_trace.release += release;
    g_trace.last_node[last_node]++;
    struct phase_op * o = &g_trace.op[op];
    o->n++; o->skew += last - last_min; o->sync += sync; o->release += release;
    const int id[2] = { seg >= 0 ? seg >> 1 : -1, seg >= 0 && (seg & 1) ? seg >> 1 : -1 };
    for (int kind = 0; kind < 2; ++kind) {
        struct seg_cur * c = &cur[kind];
        if (id[kind] != c->id) { seg_flush(c, &g_trace.seg[kind]); c->id = id[kind]; }
        if (c->id < 0) continue;
        c->nb++;
        c->synced += last - start;
        c->sync   += sync;
        for (int j = 0; j < MAX_NODES; ++j) if (nd[j].n) c->node_sum[j] += nd[j].last - nd[j].start;
    }
}

// ------------------------------------------------------------------------------------------------- after every graph

static void aggregate(const struct ggml_cgraph * g, int nth) {
    if (nth <= 1 || nth > MAX_THREADS) return;
    const uint64_t t_begin = ticks();
    const int n = g_n[0];
    for (int t = 0; t < nth; ++t) if (g_n[t] < 0) { g_stats.overflow++; return; }
    for (int t = 0; t < nth; ++t) if (g_n[t] != n) { g_stats.mismatch++; return; } // e.g. cancelled
    if (nth > g_stats.n_threads) g_stats.n_threads = nth;
    if (g_stats.n_threads_min == 0 || nth < g_stats.n_threads_min) g_stats.n_threads_min = nth;
    g_stats.graphs++;

    const bool trace = g_trace_every > 0 && g_trace_seq++ % (uint64_t) g_trace_every == 0;
    struct trace_call call = { 0, 0, 0, 0 };
    int call_node = -1;
    struct seg_cur cur[2];
    memset(cur, 0, sizeof(cur));
    cur[0].id = cur[1].id = -1;
    if (trace) {
        g_trace.graphs++;
        find_segments(g);
    }

    for (int k = 0; k < n; ++k) {
        const struct barrier_rec * r0 = &g_rec[0][k];
        uint64_t rel_min = UINT64_MAX, rel_max = 0, arr_min = UINT64_MAX, arr_max = 0, work = 0, work_max = 0, wait = 0, handoff = 0;
        int latest = 0;
        bool ok = true;
        for (int t = 0; t < nth; ++t) {
            const struct barrier_rec * r = &g_rec[t][k];
            if (r->node_n != r0->node_n || r->bid != r0->bid || r->arrive < r->exit_prev) { ok = false; break; }
            const uint64_t w = r->arrive - r->exit_prev;
            work += w;
            if (w > work_max) work_max = w;
            if (r->exit_prev < rel_min) rel_min = r->exit_prev;
            if (r->exit_prev > rel_max) rel_max = r->exit_prev;
            if (r->arrive < arr_min)    arr_min = r->arrive;
            if (r->arrive > arr_max)    { arr_max = r->arrive; latest = t; }
        }
        if (!ok) { g_stats.mismatch++; break; }
        for (int t = 0; t < nth; ++t) {
            const struct barrier_rec * r = &g_rec[t][k];
            wait += arr_max - r->arrive;
            if (r->leave > arr_max) handoff += r->leave - arr_max;
            g_stats.thr_wait[t] += arr_max - r->arrive;
            g_stats.thr_work[t] += r->arrive - r->exit_prev;
        }
        g_stats.thr_last[latest]++;
        g_stats.barriers++;
        const int op = g->nodes[r0->node_n]->op;
        struct barrier_op * o = &g_stats.op[op];
        o->n++;
        o->passes    += (uint64_t) nth;
        o->compute   += work;
        o->imbalance += wait;
        o->handoff   += handoff;
        o->last_node[g_node[latest]]++;
        if (!trace) continue;

        trace_phases(nth, k, op, g_segbuf[r0->node_n], cur);
        if (r0->node_n != call_node) { // its nodes end where the next call starts
            int end = g->n_nodes;
            for (int i = k + 1; i < n; ++i) if (g_rec[0][i].node_n != r0->node_n) { end = g_rec[0][i].node_n; break; }
            call = trace_resolve(g, r0->node_n, end);
            call_node = r0->node_n;
        }
        struct trace_entry * e = trace_find(g, r0, &call, nth);
        if (!e) { g_trace.dropped++; continue; }
        const uint64_t mean = work/(uint64_t) nth;
        const struct barrier_rec * rl = &g_rec[latest][k];
        e->n++;
        e->completion += arr_max - rel_min;
        e->rel_spread += rel_max - rel_min;
        e->arr_spread += arr_max - arr_min;
        e->work_mean  += mean;
        e->work_max   += work_max;
        e->wait_sum   += wait;
        e->late_rel   += rl->exit_prev - rel_min;
        e->late_work  += (int64_t) (rl->arrive - rl->exit_prev) - (int64_t) mean;
        if (latest < TRACE_TOP) e->latest[latest]++;
        if (g_node[latest] == 0) e->latest_node0++;
    }
    if (trace) for (int kind = 0; kind < 2; ++kind) seg_flush(&cur[kind], &g_trace.seg[kind]);
    g_stats.agg_ticks += ticks() - t_begin;
}

// ---------------------------------------------------------------------------------------------------------- printing

static void print_phases(void) {
    if (!g_trace.n) return;
    const double n = (double) g_trace.n, crit = ms_of(g_trace.crit);
    fprintf(stderr, "barrier phases (%llu barriers of workers on several nodes):\n", (unsigned long long) g_trace.n);
    const char * label[5] = { "critical path (first previous exit -> last arrival)",
                              "node skew (last node - first node to finish)",
                              "arrival spread within a node (mean)",
                              "leader sync (last arrival -> last node leader released)",
                              "release (node leader released -> its last worker)" };
    const uint64_t val[5] = { g_trace.crit, g_trace.skew, g_trace.spread, g_trace.sync, g_trace.release };
    for (int i = 0; i < 5; ++i) {
        fprintf(stderr, "  %-56s %9.2f ms %8.2f us/barrier", label[i], ms_of(val[i]), 1000.0*ms_of(val[i])/n);
        if (i) fprintf(stderr, "  %5.1f%% of the critical path", crit > 0 ? 100.0*ms_of(val[i])/crit : 0.0);
        fprintf(stderr, "\n");
    }
    fprintf(stderr, "  last node:");
    for (int j = 0; j < MAX_NODES; ++j) if (g_trace.last_node[j]) fprintf(stderr, "  node%d %.1f%%", j, 100.0*g_trace.last_node[j]/n);
    fprintf(stderr, "\n  if each node ran a segment on its own (estimate: work, waits and releases as measured, without the cost of a sum):\n");
    fprintf(stderr, "  %-6s %8s %9s %10s %14s %14s %8s %16s\n", "kind", "segments", "barriers", "synced_ms", "independent_ms", "est_gain_ms", "%crit", "leader_sync_ms");
    for (int kind = 0; kind < 2; ++kind) {
        const struct phase_seg * s = &g_trace.seg[kind];
        const double gain = ms_of(s->synced) - ms_of(s->indep);
        fprintf(stderr, "  %-6s %8llu %9llu %10.2f %14.2f %14.2f %7.1f%% %16.2f\n", kind ? "ffn" : "layer", (unsigned long long) s->segs,
                (unsigned long long) s->barriers, ms_of(s->synced), ms_of(s->indep), gain, crit > 0 ? 100.0*gain/crit : 0.0, ms_of(s->sync));
    }
    fprintf(stderr, "  %-22s %9s %9s %9s %10s %9s\n", "op (top by node skew)", "barriers", "skew_ms", "sync_ms", "release_ms", "skew_us");
    bool done[GGML_OP_COUNT] = { false };
    for (int i = 0; i < 12; ++i) {
        int b = -1;
        for (int op = 0; op < GGML_OP_COUNT; ++op) if (g_trace.op[op].n && !done[op] && (b < 0 || g_trace.op[op].skew > g_trace.op[b].skew)) b = op;
        if (b < 0) break;
        done[b] = true;
        const struct phase_op * o = &g_trace.op[b];
        fprintf(stderr, "  %-22s %9llu %9.2f %9.2f %10.2f %9.2f\n", ggml_op_name((enum ggml_op) b), (unsigned long long) o->n,
                ms_of(o->skew), ms_of(o->sync), ms_of(o->release), 1000.0*ms_of(o->skew)/(double) o->n);
    }
}

static int by_completion(const void * a, const void * b) {
    const struct trace_entry * x = *(const struct trace_entry * const *) a, * y = *(const struct trace_entry * const *) b;
    return x->completion < y->completion ? 1 : x->completion > y->completion ? -1 : 0;
}

static void print_trace(void) {
    const struct trace_entry * list[TRACE_KEYS];
    int m = 0;
    uint64_t total = 0;
    for (int i = 0; i < TRACE_KEYS; ++i) if (g_trace.entry[i].n) { list[m++] = &g_trace.entry[i]; total += g_trace.entry[i].completion; }
    if (!m) return;
    qsort(list, (size_t) m, sizeof(list[0]), by_completion);
    fprintf(stderr, "barrier trace (%llu graphs, every %d): %d keys, %.1f ms completion total\n", (unsigned long long) g_trace.graphs, g_trace_every, m, ms_of(total));
    if (g_trace.dropped) fprintf(stderr, "  WARNING: %llu barriers dropped, the table is full\n", (unsigned long long) g_trace.dropped);
    fprintf(stderr, "  K, src0 = size and type of src[0] (weights); chain = nodes computed together: their rows / MB of weights; b# = barrier within\n"
                    "  the operation; compl = first previous exit -> last arrival; rel, arr = spread of the exits before and of the arrivals; work =\n"
                    "  mean, wmax = largest over the workers; wait = sum over the workers; latest = worker that arrives last; n0_lst = it is on node 0;\n"
                    "  late_rel = its delay at the start; late_work = its work minus the mean\n");
    fprintf(stderr, "  %-18s %-16s %6s %-9s %-16s %3s %4s %8s %9s %6s %8s %7s %8s %8s %7s %9s  %-20s %6s %8s %9s\n", "op", "shape", "K", "src0", "chain:rows/MB",
            "b#", "team", "barriers", "compl_ms", "%", "compl_us", "rel_us", "work_us", "wmax_us", "arr_us", "wait_ms", "latest (share)", "n0_lst", "late_rel", "late_work");
    for (int i = 0; i < m && i < 30; ++i) {
        const struct trace_entry * e = list[i];
        const double n = (double) e->n, us = 1.0/n/g_ticks_per_us;
        int t1 = 0, t2 = 1;
        if (e->latest[t2] > e->latest[t1]) { t1 = 1; t2 = 0; }
        for (int t = 2; t < TRACE_TOP; ++t) {
            if (e->latest[t] > e->latest[t1])      { t2 = t1; t1 = t; }
            else if (e->latest[t] > e->latest[t2]) { t2 = t; }
        }
        char shape[40], chain[48], latest[48];
        snprintf(shape,  sizeof(shape),  "%lldx%lldx%lld", (long long) e->ne[0], (long long) e->ne[1], (long long) e->ne[2]);
        snprintf(chain,  sizeof(chain),  "%d:%lld/%.1f", e->call.chain, (long long) e->call.rows, e->call.bytes/1e6);
        snprintf(latest, sizeof(latest), "t%d %.0f%%, t%d %.0f%%", t1, 100.0*e->latest[t1]/n, t2, 100.0*e->latest[t2]/n);
        fprintf(stderr, "  %-18s %-16s %6lld %-9s %-16s %3d %4d %8llu %9.2f %5.1f%% %8.2f %7.2f %8.2f %8.2f %7.2f %9.2f  %-20s %5.1f%% %8.2f %9.2f\n",
                ggml_op_name((enum ggml_op) e->op), shape, (long long) e->k, e->wtype >= 0 ? ggml_type_name((enum ggml_type) e->wtype) : "-", chain, e->bid, e->team,
                (unsigned long long) e->n, ms_of(e->completion), 100.0*e->completion/(double) total, e->completion*us, e->rel_spread*us, e->work_mean*us, e->work_max*us,
                e->arr_spread*us, ms_of(e->wait_sum), latest, 100.0*e->latest_node0/n, e->late_rel*us, e->late_work*us);
    }
    for (int i = 0, header = 0; i < m && i < 30; ++i) {
        const struct trace_entry * e = list[i];
        bool seen = e->call.chain <= 1;
        for (int j = 0; j < i; ++j) seen = seen || list[j]->call.sig == e->call.sig;
        if (seen) continue;
        if (!header++) fprintf(stderr, "  chains (ne0:K:src0 of every node):\n");
        fprintf(stderr, "  %-18s %lldx%lldx%lld %d:%lld  %s\n", ggml_op_name((enum ggml_op) e->op), (long long) e->ne[0], (long long) e->ne[1], (long long) e->ne[2],
                e->call.chain, (long long) e->call.rows, e->members);
    }
    print_phases();
}

static void reset(void) {
    memset(&g_stats, 0, sizeof(g_stats));
    memset(&g_trace, 0, sizeof(g_trace));
    atomic_store(&g_overlap, 0);
    g_stats.t0_us = ggml_time_us();
}

static void print_reset(void) {
    if (g_stats.overflow) fprintf(stderr, "NUMA barrier stats: %llu graphs with more than %d barriers skipped\n", (unsigned long long) g_stats.overflow, MAX_RECORDS);
    if (g_stats.mismatch) fprintf(stderr, "NUMA barrier stats: %llu graphs skipped, their workers passed different barriers\n", (unsigned long long) g_stats.mismatch);
    if (atomic_load(&g_overlap)) fprintf(stderr, "NUMA barrier stats: %lld graphs skipped, computed at the same time as another one\n", (long long) atomic_load(&g_overlap));
    uint64_t compute = 0, imbalance = 0, handoff = 0;
    for (int op = 0; op < GGML_OP_COUNT; ++op) { compute += g_stats.op[op].compute; imbalance += g_stats.op[op].imbalance; handoff += g_stats.op[op].handoff; }
    const double total = (double) (compute + imbalance + handoff);
    if (g_stats.graphs == 0 || total <= 0) { reset(); return; }
    bool node_used[MAX_NODES] = { false };
    for (int t = 0; t < g_stats.n_threads; ++t) node_used[g_node[t]] = true;

    fprintf(stderr, "\n=== NUMA barrier stats: %lld graphs of up to 32 tokens, %d threads, %.1f s ===\n",
            (long long) g_stats.graphs, g_stats.n_threads, (ggml_time_us() - g_stats.t0_us)/1e6);
    fprintf(stderr, "sorting the records: %.1f us per graph, between the graphs\n", g_stats.agg_ticks/g_ticks_per_us/g_stats.graphs);
    if (g_stats.n_threads_min != g_stats.n_threads) fprintf(stderr, "graphs with %d..%d threads (e.g. -td)\n", g_stats.n_threads_min, g_stats.n_threads);
    fprintf(stderr, "thread time: compute %.1f%%  imbalance %.1f%%  handoff %.1f%%\n", 100.0*compute/total, 100.0*imbalance/total, 100.0*handoff/total);
    fprintf(stderr, "%-24s %9s %10s %10s %10s %8s %8s", "op", "barriers", "compute_us", "imbal_us", "handoff_us", "imbal%", "hand%");
    for (int k = 0; k < MAX_NODES; ++k) if (node_used[k]) fprintf(stderr, "  last_n%d", k);
    fprintf(stderr, "\n");
    for (int op = 0; op < GGML_OP_COUNT; ++op) {
        const struct barrier_op * o = &g_stats.op[op];
        if (!o->n) continue;
        const double us = 1.0/(double) o->passes/g_ticks_per_us;
        fprintf(stderr, "%-24s %9llu %10.2f %10.2f %10.2f %7.1f%% %7.1f%%", ggml_op_name((enum ggml_op) op), (unsigned long long) o->n,
                o->compute*us, o->imbalance*us, o->handoff*us, 100.0*o->imbalance/total, 100.0*o->handoff/total);
        for (int k = 0; k < MAX_NODES; ++k) if (node_used[k]) fprintf(stderr, "  %6.1f%%", 100.0*o->last_node[k]/(double) o->n);
        fprintf(stderr, "\n");
    }
    fprintf(stderr, "per thread: last = share of the barriers where it arrives last; work/wait = us per barrier\n");
    for (int t = 0; t < g_stats.n_threads; ++t) {
        const double us = 1.0/(double) g_stats.barriers/g_ticks_per_us;
        fprintf(stderr, "  t%-3d node %d  last %5.1f%%  work %7.2f  wait %7.2f%s", t, g_node[t], 100.0*g_stats.thr_last[t]/(double) g_stats.barriers,
                g_stats.thr_work[t]*us, g_stats.thr_wait[t]*us, t % 3 == 2 || t == g_stats.n_threads - 1 ? "\n" : "  |");
    }
    if (g_trace_every > 0) print_trace();
    reset();
}

// ------------------------------------------------------------------------------------------------------------- hooks

static void acquire(void) { while (atomic_flag_test_and_set(&g_in_use)) {} }

static void init(void) { // the caller holds g_in_use
    const char * e = getenv("GGML_NUMA_BARRIER_STATS");
    const char * t = getenv("GGML_NUMA_BARRIER_TRACE");
    int every = !e ? 0 : strcmp(e, "req") == 0 ? INT_MAX : atoi(e);
    if (every < 0) every = 0;
    if (every > 0) {
#if defined(__x86_64__)
        const int64_t  t0 = ggml_time_ns();
        const uint64_t c0 = ticks();
        int64_t t1;
        do { t1 = ggml_time_ns(); } while (t1 - t0 < 20000000);
        g_ticks_per_us = 1000.0*(double) (ticks() - c0)/(double) (t1 - t0);
#else
        g_ticks_per_us = 1000.0;
#endif
        g_trace_every = t ? atoi(t) : 0;
        reset();
        fprintf(stderr, "ggml: NUMA barrier stats on, trace %s\n", g_trace_every > 0 ? "on" : "off");
    }
    atomic_store(&g_every, every);
}

void ggml_barrier_stats_graph_begin(const struct ggml_cgraph * cgraph) {
    if (atomic_load(&g_every) == 0 || cgraph->n_batch > 32) return;
    if (atomic_flag_test_and_set(&g_in_use)) {
        atomic_fetch_add(&g_overlap, 1);
        return;
    }
    if (atomic_load(&g_every) < 0) init();
    if (atomic_load(&g_every) == 0) {
        atomic_flag_clear(&g_in_use);
        return;
    }
    atomic_store(&g_graph, cgraph);
}

void ggml_barrier_stats_graph_end(const struct ggml_cgraph * cgraph, int n_threads) {
    if (atomic_load(&g_graph) != cgraph) return;
    aggregate(cgraph, n_threads);
    if (g_stats.graphs >= atomic_load(&g_every)) print_reset();
    atomic_store(&g_graph, NULL);
    atomic_flag_clear(&g_in_use);
}

void ggml_barrier_stats_worker_begin(const struct ggml_cgraph * cgraph, int ith, int node) {
    tl_rec = NULL;
    if (atomic_load(&g_graph) != cgraph || ith >= MAX_THREADS) return;
    if (!g_rec[ith]) { // by the worker, so that it is on its node
        g_rec[ith] = (struct barrier_rec *) malloc(MAX_RECORDS*sizeof(struct barrier_rec));
        GGML_ASSERT(g_rec[ith]);
        memset(g_rec[ith], 0, MAX_RECORDS*sizeof(struct barrier_rec));
    }
    g_node[ith] = node >= 0 ? node : current_node();
    tl_rec  = g_rec[ith];
    tl_n    = 0;
    tl_exit = ticks();
}

void ggml_barrier_stats_worker_end(int ith) {
    if (!tl_rec) return;
    g_n[ith] = tl_n <= MAX_RECORDS ? tl_n : -1;
    tl_rec = NULL;
}

void ggml_barrier_stats_node(int node_n) {
    tl_node_n = node_n;
    tl_bid    = 0;
}

bool ggml_barrier_stats_arrive(void) {
    if (!tl_rec) return false;
    if (tl_n < MAX_RECORDS) {
        struct barrier_rec * r = &tl_rec[tl_n];
        r->exit_prev = tl_exit;
        r->node_n    = tl_node_n;
        r->bid       = (int16_t) tl_bid;
        r->leader    = 0;
        r->arrive    = ticks();
    }
    return true;
}

void ggml_barrier_stats_leader(void) {
    if (!tl_rec || tl_n >= MAX_RECORDS) return;
    tl_rec[tl_n].leader   = 1;
    tl_rec[tl_n].released = ticks();
}

void ggml_barrier_stats_leave(void) {
    tl_exit = ticks();
    if (tl_n < MAX_RECORDS) {
        tl_rec[tl_n].leave = tl_exit;
        if (!tl_rec[tl_n].leader) tl_rec[tl_n].released = tl_exit;
    }
    tl_n++;
    tl_bid++;
}

bool ggml_barrier_stats_per_request(void) {
    if (atomic_load(&g_every) < 0) {
        acquire();
        if (atomic_load(&g_every) < 0) init();
        atomic_flag_clear(&g_in_use);
    }
    return atomic_load(&g_every) == INT_MAX;
}

void ggml_barrier_stats_reset(void) {
    if (!ggml_barrier_stats_per_request()) return;
    acquire();
    reset();
    atomic_flag_clear(&g_in_use);
}

void ggml_barrier_stats_print(void) {
    if (!ggml_barrier_stats_per_request()) return;
    acquire();
    print_reset();
    atomic_flag_clear(&g_in_use);
}
