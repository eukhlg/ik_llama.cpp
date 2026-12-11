#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_BARRIER_SIZE 256
#define GGML_BARRIER_ALIGN 64

// Callbacks keep the barrier independent of the NUMA implementation.
// node_for_thread must return a stable node in [0, num_nodes) for each worker.
// alloc must return memory aligned to GGML_BARRIER_ALIGN and bound to the requested node.
struct ggml_barrier_numa {
    size_t num_nodes;
    int (*node_for_thread)(int ith, int nth);
    void * (*alloc)(size_t size, int node);
    void (*free)(void * ptr, size_t size);
};

// Storage must provide GGML_BARRIER_SIZE bytes aligned to GGML_BARRIER_ALIGN.
void ggml_barrier_init(void * barrier, size_t num_threads, int batch_size);
// One group per active node, with its counters in node-local memory. Serial graphs reuse an
// exclusively leased process-lifetime cache; overlapping graphs use private allocations.
// Destroy only after all workers have finished. On setup failure, release partial allocations
// and fall back to standard hierarchical grouping, warning only once per process.
void ggml_barrier_init_numa(void * barrier, size_t num_threads, int batch_size, const struct ggml_barrier_numa * numa);

void ggml_barrier_destroy(void * barrier);

void ggml_barrier_arrive_and_wait(void * barrier, size_t tid);

#ifdef __cplusplus
}
#endif
