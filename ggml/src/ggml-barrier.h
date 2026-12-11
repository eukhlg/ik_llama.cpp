#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_BARRIER_SIZE 256
#define GGML_BARRIER_ALIGN 64

// The worker map keeps the barrier independent of the NUMA implementation.
// node_for_thread must return a stable node in [0, num_nodes) for each worker.
struct ggml_barrier_numa {
    size_t num_nodes;
    int (*node_for_thread)(int ith, int nth);
};

// Storage must provide GGML_BARRIER_SIZE bytes aligned to GGML_BARRIER_ALIGN.
void ggml_barrier_init(void * barrier, size_t num_threads, int batch_size);
// Preserve the standard group-size heuristic, but never let a group span NUMA nodes.
// Counters use the standard aligned allocator, without explicit NUMA page placement.
// Destroy only after all workers have finished. On setup failure, release partial allocations
// and fall back to standard hierarchical grouping, warning only once per process.
void ggml_barrier_init_numa(void * barrier, size_t num_threads, int batch_size, const struct ggml_barrier_numa * numa);

void ggml_barrier_destroy(void * barrier);

void ggml_barrier_arrive_and_wait(void * barrier, size_t tid);

#ifdef __cplusplus
}
#endif
