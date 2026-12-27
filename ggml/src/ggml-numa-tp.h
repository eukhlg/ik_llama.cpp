//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
#pragma once

// CPU tensor parallelism over two NUMA nodes (--numa tp). Internal, not part of the installed API.
//
// Each node is a rank with its own weights, KV cache, compute buffers and worker team. The ranks take the
// place of the GPUs in split mode 'graph': a partitioned weight has one descriptor per rank in its `extra`
// (ggml_split_tensor_t), and GGML_OP_REDUCE sums the partial results of the ranks in place.

#ifdef GGML_NUMA_SHARD

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-profile.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#define GGML_NUMA_TP_RANKS 2

// --numa tp is on and the process can use exactly two nodes
GGML_API bool ggml_numa_tp_active();
// --numa tp is on, whatever the topology
GGML_API bool ggml_numa_tp_requested_mode();

// Memory of one rank, bound to its node. Not a host buffer type: the scheduler must copy and synchronize
// whenever another backend reads it. The data can still be addressed directly.
GGML_API ggml_backend_buffer_type_t ggml_backend_numa_rank_buffer_type(int rank);
// rank of a rank buffer type, -1 for any other type
GGML_API int ggml_backend_buft_numa_rank(ggml_backend_buffer_type_t buft);

// Parents of partitioned tensors. A parent has no storage: allocating a context with this type places the
// rank tensors listed in the parents' extra into one buffer per rank.
GGML_API ggml_backend_buffer_type_t ggml_backend_numa_split_buffer_type();
GGML_API bool ggml_backend_buffer_is_numa_split(ggml_backend_buffer_t buffer);
GGML_API ggml_backend_buffer_t ggml_backend_numa_split_alloc_ctx_tensors(ggml_context * ctx);
// bytes the ranks need for the partitioned tensors of ctx; false (with a message) if a tensor has no partition
GGML_API bool ggml_backend_numa_split_plan(const ggml_context * ctx, size_t size[GGML_NUMA_TP_RANKS]);

// Read the partitions of `parent` from its source: read(dst, offset, size) reads bytes of the unsplit tensor.
// Rows go straight to their rank; slices of a row are scattered through a staging buffer of at most
// `max_staging` bytes, but at least one row. Returns the staging bytes used. Throws for layouts that cannot be cut.
using ggml_numa_tp_read = std::function<void(void * dst, size_t offset, size_t size)>;
GGML_API size_t ggml_numa_tp_load(const ggml_tensor * parent, const ggml_numa_tp_read & read, size_t max_staging);
// The inverse: bytes [offset, offset + size) of the unsplit tensor, copied from the ranks without a buffer in between.
// False (with a message, dst untouched) if the range is outside of the tensor, or if the ranks do not hold pieces of
// the parent's type any more: run-time repacking interleaves the rows a rank holds, and there is no way back.
GGML_API bool ggml_numa_tp_gather(const ggml_tensor * parent, void * dst, size_t offset, size_t size);
// Can it be read back at all? ggml_backend_tensor_get() of a tensor that cannot aborts with a message, like it does for
// a range outside of a tensor: it returns nothing, no exception may leave the backend interface, and zeros would look
// like weights. Ask first when the weights may have been repacked.
GGML_API bool ggml_numa_tp_can_gather(const ggml_tensor * parent);

// Backend of one rank. All rank backends of a process share one worker team per node.
GGML_API ggml_backend_t ggml_backend_numa_rank_init(int rank);
GGML_API bool ggml_backend_is_numa_rank(ggml_backend_t backend);
GGML_API int  ggml_backend_numa_rank(ggml_backend_t backend);
GGML_API void ggml_backend_numa_rank_set_n_threads(ggml_backend_t backend, int n_threads); // of this rank
GGML_API void ggml_backend_numa_rank_set_abort_callback(ggml_backend_t backend, ggml_abort_callback cb, void * data);

// Run fn(rank) on both teams at the same time and wait for both. Inside fn the rank backends compute on the
// calling team. False if fn threw on a rank (the message is printed).
bool ggml_numa_tp_run(ggml_backend_t rank0, ggml_backend_t rank1, const std::function<void(int)> & fn);
// Both teams wait for each other (inside ggml_numa_tp_run only). False if the other one has left with an
// exception: return from fn then, it will not come back.
bool ggml_numa_tp_sync(int rank);
// Sum the two operands of a validated GGML_OP_REDUCE node into both of them. Called by both teams.
void ggml_numa_tp_reduce(int rank, ggml_tensor * node);

// One parallel region per rank for all of its segments. GGML_NUMA_TP_TEAM=0: one for every segment.
bool ggml_numa_tp_shares_team();
// Segments that are ready to run on a team, kept while their graph is reused
struct ggml_numa_tp_prepared;
// On worker 0 of a rank, before ggml_numa_tp_walk: prepare all of its segments. NULL entries stay NULL.
ggml_status ggml_numa_tp_prepare(ggml_backend_t rank, const std::vector<const ggml_cgraph *> & graphs, std::vector<ggml_numa_tp_prepared *> & prepared);

// A worker while its rank goes through the list of splits. All workers of a rank make the same calls in the same order,
// and with the same arguments: nothing they branch on may be shared data that can change meanwhile.
struct ggml_numa_tp_worker {
    const int rank, ith, nth;
    struct ggml_numa_tp_teams * const teams;
    bool ok = true; // false: one of the ranks has failed. The same on all workers, and after a sync on both ranks

    // Both ranks meet. All work of this rank from before is done when a worker comes back, whoever has done it, and so is
    // that of the other rank. False if the other rank has left with an exception: leave too, it will not come back.
    bool sync();
    // Only worker 0 calls fn. The others help if it has a large block to copy. False if fn threw: leave.
    bool leader(const std::function<void()> & fn);
    ggml_status compute(ggml_numa_tp_prepared * segment);
    // Like ggml_numa_tp_reduce, on all workers. A sync has to follow.
    void reduce(ggml_tensor * node);

    uint64_t ticket = 0;
    uint32_t n_posts = 0;
};
// On worker 0 of a rank, inside ggml_numa_tp_run: call fn on all workers if they share a region, otherwise only on worker 0,
// which starts a region for each segment. Throws what worker 0 has thrown.
void ggml_numa_tp_walk(bool shared_team, const std::function<void(ggml_numa_tp_worker &)> & fn);

// Copy memory outside of a graph: the team of each rank copies its own list, both at the same time. False if a rank
// failed; the copies may be incomplete then.
struct ggml_host_copy_range;
GGML_API bool ggml_numa_tp_copy(ggml_backend_t rank0, ggml_backend_t rank1, const std::vector<ggml_host_copy_range> (&copies)[GGML_NUMA_TP_RANKS]);

// true for a reduction that has to be computed
bool ggml_numa_tp_is_reduce(const ggml_tensor * node);
// First node that would read or write a partitioned tensor through its parent, which has no storage. NULL: none.
GGML_API const ggml_tensor * ggml_numa_tp_find_unsupported(const ggml_cgraph * graph);

// One split of the scheduler and the rank that computes it
struct ggml_numa_tp_segment {
    const ggml_cgraph * graph;
    int rank;
    std::vector<const ggml_tensor *> inputs = {}; // copies made on this rank before the split starts, also before its sum
};
// Check everything the executor relies on, before it starts: the ranks, types, shapes, memory and lifetime of the
// partial results of every sum, and the aliases made by FAKE_CPY. Addresses are only checked if `allocated`.
// Prints the first problem and returns false. Meant for graph allocation, not for every evaluation.
GGML_API bool ggml_numa_tp_validate(const ggml_numa_tp_segment * segments, int n_segments, bool allocated);

// GGML_NUMA_TP_CHECK=1: compare the MoE routing of the ranks. Each rank routes on its own, from the same input and
// its own copy of the weights, so the selected experts and their coefficients must be equal bit by bit.
GGML_API bool ggml_numa_tp_check_enabled();
// Mark the final routing tensors of a layer, so that they live until the end of the graph.
GGML_API void ggml_numa_tp_mark_routing(ggml_tensor * experts, ggml_tensor * coefficients, int il);
// Compare the marked tensors after the evaluation, with nothing running. Returns how many differ and prints the first
// ones. A tensor that only one rank has counts as different, and so does a graph without the stats.routing_expected
// tensors per rank.
GGML_API int ggml_numa_tp_check_routing(const ggml_numa_tp_segment * segments, int n_segments, struct ggml_numa_tp_stats & stats);

// What a graph is for. The caller names the next graph, the executor does not know. Time outside of the graphs is
// counted by llama_decode_stats.
enum ggml_numa_tp_phase {
    GGML_NUMA_TP_PREFILL,
    GGML_NUMA_TP_DECODE,     // one token
    GGML_NUMA_TP_VERIFY,     // a few tokens, all with an output: checks a draft
    GGML_NUMA_TP_REPLAY,     // accepted tokens again, after the recurrent state was restored
    GGML_NUMA_TP_MTP_WARMUP, // MTP layer over the prompt
    GGML_NUMA_TP_MTP_UPDATE, // MTP layer over accepted tokens
    GGML_NUMA_TP_MTP_DRAFT,
    GGML_NUMA_TP_OTHER,      // not named: context shift, defragmentation, tests
    GGML_NUMA_TP_N_PHASES,
};

// Counters of one phase (GGML_NUMA_TP_STATS=1). The times of a rank do not overlap; with the time that is not
// covered by any of them they add up to t_total_us.
struct ggml_numa_tp_phase_stats {
    struct rank_times {
        int64_t start  = 0; // until the coordinator of the rank runs
        int64_t layers = 0; // computing everything but the output layer
        int64_t head   = 0; // computing the output layer (of the target or the MTP model)
        int64_t plan   = 0; // preparing segments
        int64_t reduce = 0; // summing
        int64_t copy   = 0; // copying split inputs
        int64_t arrive = 0; // waiting until the other rank has its partial result or the source of a copy
        int64_t leave  = 0; // waiting until the other rank has summed or copied
        int64_t tail   = 0; // done, the other rank is not
        int64_t teams  = 0; // number of parallel regions
        int64_t late   = 0; // until the last worker of a shared region has started, inside of the other times
    } rank[GGML_NUMA_TP_RANKS];
    int64_t graphs = 0, tokens = 0, segments = 0, reduces = 0, copies = 0;
    int64_t reduce_bytes = 0, copy_bytes = 0;
    int64_t plans_reused = 0, plans_made = 0; // segments
    int64_t pin_calls = 0;                    // system calls to pin a thread
    int64_t t_total_us = 0;
};

// Time of the nodes of one graph on both ranks. The ranks work at the same time, so their times must not be added.
// Between two synchronization points only the rank that arrives last decides how long it takes. `path` has the work of
// that rank for every section, and with the entries of the kinds below it adds up to the wall time.
struct ggml_numa_tp_profile {
    // next to those of ggml_time_kind
    enum kind { SUM = GGML_TIME_KINDS, COPY, SYNC, DISPATCH, PLAN, SUBMIT, WAKE, FINISH };
    // SYNC: from the arrival of the last rank until it continues. PLAN: looking up or preparing a segment. SUBMIT: until
    // the caller has handed over the job. WAKE: from there until the coordinator runs. FINISH: from the last
    // coordinator to the caller. DISPATCH: what is left.
    std::vector<ggml_node_time> path;
    std::vector<ggml_node_time> rank[GGML_NUMA_TP_RANKS]; // all work of a rank: nodes, sums, copies ...
    int n[GGML_NUMA_TP_RANKS] = {0, 0};                   // ... of the last graph
    int64_t wall_ns = 0;
    int64_t wait_ns[GGML_NUMA_TP_RANKS] = {0, 0};         // at synchronization points

    struct sync_point { int64_t before, after; int n_entries; };
    std::vector<sync_point> syncs[GGML_NUMA_TP_RANKS];
    int64_t submitted[GGML_NUMA_TP_RANKS] = {0, 0}, begin[GGML_NUMA_TP_RANKS] = {0, 0}, end[GGML_NUMA_TP_RANKS] = {0, 0};

    // times of the caller. False if a rank did not finish.
    GGML_API bool build_path(int64_t t_start, int64_t t_end);
};

struct ggml_numa_tp_stats {
    ggml_numa_tp_profile * profile = nullptr; // filled by the next graphs, NULL: off
    ggml_numa_tp_phase_stats phase[GGML_NUMA_TP_N_PHASES];
    ggml_numa_tp_phase next = GGML_NUMA_TP_OTHER;
    int    n_threads[GGML_NUMA_TP_RANKS] = {0, 0}; // observed team sizes
    double region_us[GGML_NUMA_TP_RANKS] = {0, 0}; // an empty parallel region
    int64_t routing_checked = 0, routing_different = 0, routing_missing = 0; // tensors, GGML_NUMA_TP_CHECK=1
    int     routing_expected = -1; // tensors per rank in the next graph, -1: unknown
};
GGML_API bool ggml_numa_tp_stats_enabled();
// The counters of a context belong to its rank 0 backend. One context is evaluated by one thread at a time.
GGML_API ggml_numa_tp_stats & ggml_numa_tp_stats_get(ggml_backend_t rank0);
// Name the next graph
GGML_API void ggml_numa_tp_stats_begin(ggml_backend_t rank0, ggml_numa_tp_phase phase, int n_tokens);
// Print the counters and reset them
GGML_API void ggml_numa_tp_stats_print(ggml_backend_t rank0);
GGML_API void ggml_numa_tp_stats_reset(ggml_backend_t rank0);

// How many splits of the allocated graph get their inputs before the previous split runs. For tests.
GGML_API int ggml_backend_sched_n_early_inputs(ggml_backend_sched_t sched);

// true for the nodes that compute logits
bool ggml_numa_tp_is_head(const ggml_tensor * node);
// What the calling rank has done to compute segments since the last call. Resets it.
struct ggml_numa_tp_segment_costs {
    int64_t t_plan_us = 0, regions = 0, plans_reused = 0, plans_made = 0, late_us = 0;
};
ggml_numa_tp_segment_costs ggml_numa_tp_take_costs();

#endif
