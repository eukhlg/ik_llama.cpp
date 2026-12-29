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
struct ggml_numa_tp_routing_stats {
    int64_t checked = 0, different = 0, missing = 0; // tensors
    int     expected = -1;                           // per rank in the next graph, -1: unknown
};
// Compare the marked tensors after the evaluation, with nothing running. Returns how many differ and prints the first
// ones. A tensor that only one rank has counts as different, and so does a graph without the expected tensors.
GGML_API int ggml_numa_tp_check_routing(const ggml_numa_tp_segment * segments, int n_segments, ggml_numa_tp_routing_stats & stats);
// Those of a context belong to its rank 0 backend, which prints them when it is freed.
GGML_API ggml_numa_tp_routing_stats & ggml_numa_tp_routing_stats_get(ggml_backend_t rank0);

// How many splits of the allocated graph get their inputs before the previous split runs. For tests.
GGML_API int ggml_backend_sched_n_early_inputs(ggml_backend_sched_t sched);

#endif
