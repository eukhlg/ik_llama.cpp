#include "ggml-barrier.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <assert.h>
#include <limits.h>
#include <string.h>

#ifndef CACHE_LINE_SIZE
#define CACHE_LINE_SIZE 64
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#define HB_ALIGN(n)        __declspec(align(n))
#define HB_THREAD_LOCAL    __declspec(thread)

typedef volatile long           hb_atomic_u32_t;
typedef volatile long long      hb_atomic_u64_t;
typedef volatile unsigned char  hb_atomic_bool_t;

#if defined(_WIN64)
typedef volatile long long    hb_atomic_size_t;
#define hb_fetch_sub_size(p, v)  ((size_t)_InterlockedExchangeAdd64((p), -(long long)(v)))
#define hb_store_size_rlx(p, v)  _InterlockedExchange64((p), (long long)(v))
#define hb_exchange_size_acq_rel(p, v) ((size_t)_InterlockedExchange64((p), (long long)(v)))
#define hb_store_size_rel(p, v) _InterlockedExchange64((p), (long long)(v))
#define hb_init_size(p, v)       (*(p) = (long long)(v))
#else
typedef volatile long         hb_atomic_size_t;
#define hb_fetch_sub_size(p, v)  ((size_t)_InterlockedExchangeAdd((p), -(long)(v)))
#define hb_store_size_rlx(p, v)  _InterlockedExchange((p), (long)(v))
#define hb_exchange_size_acq_rel(p, v) ((size_t)_InterlockedExchange((p), (long)(v)))
#define hb_store_size_rel(p, v) _InterlockedExchange((p), (long)(v))
#define hb_init_size(p, v)       (*(p) = (long)(v))
#endif

#define hb_fetch_add_u64_rlx(p, v) ((uint64_t)_InterlockedExchangeAdd64((p), (long long)(v)))
#define hb_init_u64(p, v)          (*(p) = (long long)(v))

#define hb_init_bool(p, v)         (*(p) = (unsigned char)((v) ? 1 : 0))
#define hb_load_bool_acq(p)        (_ReadBarrier(), (*(p) != 0))
#define hb_store_bool_rel(p, v)    (_WriteBarrier(), (*(p) = (unsigned char)((v) ? 1 : 0)), _ReadWriteBarrier())

//static __forceinline void hb_cpu_relax(void) {
//    YieldProcessor();
//}

static __forceinline void hb_thread_yield(void) {
    SwitchToThread();
}

static int hb_aligned_alloc_groups(void ** ptr, size_t alignment, size_t size) {
    void * p = _aligned_malloc(size, alignment);
    if (!p) {
        return -1;
    }
    *ptr = p;
    return 0;
}

static void hb_aligned_free_groups(void * ptr) {
    _aligned_free(ptr);
}

#else

#include <stdatomic.h>
#include <sched.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#define HB_ALIGN(n)         _Alignas(n)
#define HB_THREAD_LOCAL    _Thread_local

typedef _Atomic uint64_t    hb_atomic_u64_t;
typedef _Atomic size_t      hb_atomic_size_t;
typedef _Atomic bool        hb_atomic_bool_t;

#define hb_init_u64(p, v)          atomic_init((p), (uint64_t)(v))
#define hb_fetch_add_u64_rlx(p, v) atomic_fetch_add_explicit((p), (uint64_t)(v), memory_order_relaxed)

#define hb_init_size(p, v)         atomic_init((p), (size_t)(v))
#define hb_fetch_sub_size(p, v)  atomic_fetch_sub_explicit((p), (size_t)(v), memory_order_acq_rel)
#define hb_store_size_rlx(p, v)    atomic_store_explicit((p), (size_t)(v), memory_order_relaxed)
#define hb_exchange_size_acq_rel(p, v) atomic_exchange_explicit((p), (size_t)(v), memory_order_acq_rel)
#define hb_store_size_rel(p, v) atomic_store_explicit((p), (size_t)(v), memory_order_release)

#define hb_init_bool(p, v)         atomic_init((p), (bool)(v))
#define hb_load_bool_acq(p)        atomic_load_explicit((p), memory_order_acquire)
#define hb_store_bool_rel(p, v)    atomic_store_explicit((p), (bool)(v), memory_order_release)

//static inline void hb_cpu_relax(void) {
//#if defined(__x86_64__) || defined(__i386__)
//    __builtin_ia32_pause();
//#elif defined(__aarch64__) || defined(__arm__)
//    __asm__ __volatile__("yield");
//#endif
//}

static inline void hb_thread_yield(void) {
    sched_yield();
}

static int hb_aligned_alloc_groups(void ** ptr, size_t alignment, size_t size) {
#if defined(_WIN32)
// Needed for mingw/clang windows build
    void * p = _aligned_malloc(size, alignment);
    if (!p) {
        return -1;
    }
    *ptr = p;
    return 0;
#else
    return posix_memalign(ptr, alignment, size);
#endif
}

static void hb_aligned_free_groups(void * ptr) {
#if defined(_WIN32)
// Needed for mingw/clang windows build
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}
#endif

static inline void hb_cpu_relax(void) {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(__APPLE__)
    __asm__ __volatile__("isb\n" ::: "memory");
#else
    __asm__ __volatile__("yield" ::: "memory");
#endif
#else
    //sched_yield();
    __asm__ __volatile__("" ::: "memory");
#endif
}

typedef struct {
    size_t size;
    HB_ALIGN(CACHE_LINE_SIZE) hb_atomic_size_t count;
    HB_ALIGN(CACHE_LINE_SIZE) hb_atomic_bool_t sense;
} barrier_group_node_t;

typedef struct {
    size_t num_nodes;
    barrier_group_node_t ** groups;
    size_t * counts; // reusable setup scratch; never accessed by workers
    int (*node_for_thread)(int ith, int nth);
    void * (*alloc)(size_t size, int node);
    void (*free)(void * ptr, size_t size);
    bool cached;
} barrier_numa_groups_t;

// One process-lifetime cache, exclusively leased until its graph has finished. Concurrent graphs
// never wait for it: they allocate private groups and free them when their own graph finishes.
static barrier_numa_groups_t g_numa_groups;
static HB_ALIGN(CACHE_LINE_SIZE) hb_atomic_size_t g_numa_groups_in_use = 0;
static hb_atomic_size_t g_numa_setup_warned = 0;

typedef struct {
    size_t num_threads;
    size_t group_size;
    size_t num_groups;
    uint64_t instance_id;
    int spin_iters;
    barrier_group_node_t * groups;
    // Keep NUMA metadata out of the fixed-size barrier storage.
    barrier_numa_groups_t * numa;
    HB_ALIGN(CACHE_LINE_SIZE) hb_atomic_size_t root_count;
    HB_ALIGN(CACHE_LINE_SIZE) hb_atomic_bool_t root_sense;
} hierarchical_barrier_t;

static size_t choose_barrier_group_size(size_t num_threads, int batch_size) {
    if (num_threads <= 8) {
        return num_threads;
    }
    size_t target = (num_threads <= 32 || batch_size > 32) ? 4 : 8;
    if (target > num_threads) {
        target = num_threads;
    }
    size_t rem = num_threads % target;
    if (rem == 1 && target > 2) {
        --target;
    }
    return target > 0 ? target : 1;
}

static void barrier_numa_groups_free_buffers(barrier_numa_groups_t * storage) {
    if (storage->groups) {
        for (size_t node = 0; node < storage->num_nodes; ++node) {
            if (storage->groups[node]) {
                storage->free(storage->groups[node], sizeof(*storage->groups[node]));
            }
        }
    }
    free(storage->groups);
    free(storage->counts);
    storage->groups = NULL;
    storage->counts = NULL;
    storage->num_nodes = 0;
    storage->node_for_thread = NULL;
    storage->alloc = NULL;
    storage->free = NULL;
}

static void barrier_numa_groups_release(barrier_numa_groups_t * storage) {
    if (storage->cached) {
        // The caller has joined all workers. Publish the resettable storage to the next graph.
        hb_store_size_rel(&g_numa_groups_in_use, 0);
    } else {
        barrier_numa_groups_free_buffers(storage);
        free(storage);
    }
}

// Reuse node-local pages without mmap/mbind/madvise/munmap on each graph. Only initialization
// and destruction access the cache lease; workers touch only their graph's counters.
static int hierarchical_barrier_init_numa_groups(hierarchical_barrier_t * b, size_t num_threads,
                                                const struct ggml_barrier_numa * numa) {
    if (!numa || !numa->num_nodes || !numa->node_for_thread || !numa->alloc || !numa->free ||
        num_threads > INT_MAX || numa->num_nodes > INT_MAX ||
        numa->num_nodes > SIZE_MAX / sizeof(barrier_group_node_t *) ||
        numa->num_nodes > SIZE_MAX / sizeof(size_t)) {
        return -1;
    }

    barrier_numa_groups_t * storage;
    if (hb_exchange_size_acq_rel(&g_numa_groups_in_use, 1) == 0) {
        storage = &g_numa_groups;
        storage->cached = true;
    } else {
        storage = (barrier_numa_groups_t *) calloc(1, sizeof(*storage));
        if (!storage) {
            return -1;
        }
    }

    // Allocator changes can imply a different placement policy; use the previous free callback
    // before replacing cached allocations. A worker-count or mapping change only needs a reset.
    if (storage->num_nodes != numa->num_nodes || storage->alloc != numa->alloc || storage->free != numa->free) {
        barrier_numa_groups_free_buffers(storage);
        storage->num_nodes = numa->num_nodes;
        storage->alloc = numa->alloc;
        storage->free = numa->free;
        storage->groups = (barrier_group_node_t **) calloc(numa->num_nodes, sizeof(*storage->groups));
        storage->counts = (size_t *) calloc(numa->num_nodes, sizeof(*storage->counts));
        if (!storage->groups || !storage->counts) {
            goto fail;
        }
    }
    memset(storage->counts, 0, storage->num_nodes * sizeof(*storage->counts));
    for (size_t tid = 0; tid < num_threads; ++tid) {
        const int node = numa->node_for_thread((int) tid, (int) num_threads);
        if (node < 0 || (size_t) node >= numa->num_nodes) {
            goto fail;
        }
        ++storage->counts[node];
    }

    b->num_groups = 0;
    for (size_t node = 0; node < numa->num_nodes; ++node) {
        const size_t count = storage->counts[node];
        if (!count) {
            continue;
        }
        if (!storage->groups[node]) {
            storage->groups[node] = (barrier_group_node_t *) numa->alloc(sizeof(*storage->groups[node]), (int) node);
            if (!storage->groups[node]) {
                goto fail;
            }
        }
        // No worker can still access these counters: cached storage is exclusively leased,
        // and private storage belongs only to this graph. Reuse supports odd/changing team sizes.
        storage->groups[node]->size = count;
        hb_init_size(&storage->groups[node]->count, count);
        hb_init_bool(&storage->groups[node]->sense, false);
        ++b->num_groups;
    }
    storage->node_for_thread = numa->node_for_thread;
    b->numa = storage;
    return 0;

fail:
    // Private storage is freed by release; discard partial cached allocations before returning its lease.
    if (storage->cached) {
        barrier_numa_groups_free_buffers(storage);
    }
    barrier_numa_groups_release(storage);
    return -1;
}

static int hierarchical_barrier_init(hierarchical_barrier_t * b, size_t num_threads, int batch_size,
                                   size_t group_size, int spin_iters, const struct ggml_barrier_numa * numa) {
    static HB_ALIGN(8) hb_atomic_u64_t counter = 1;
    if (!b || num_threads == 0) {
        return -1;
    }
    if (group_size == 0) {
        group_size = choose_barrier_group_size(num_threads, batch_size);
    }
    if (spin_iters <= 0) {
        spin_iters = batch_size > 32 ? (1 << 17) : (1 << 15);
    }

    if (numa) {
        if (hierarchical_barrier_init_numa_groups(b, num_threads, numa) != 0) {
            return -1;
        }
    } else {
        size_t num_groups = (num_threads + group_size - 1) / group_size;
        barrier_group_node_t * groups = NULL;
        if (hb_aligned_alloc_groups((void **)&groups, CACHE_LINE_SIZE, num_groups * sizeof(*groups)) != 0) {
            return -1;
        }
        b->num_groups = num_groups;
        b->groups = groups;
        for (size_t g = 0; g < num_groups; ++g) {
            size_t start = g * group_size;
            size_t count_in_group = num_threads - start;
            if (count_in_group > group_size) {
                count_in_group = group_size;
            }
            groups[g].size = count_in_group;
            hb_init_size(&groups[g].count, count_in_group);
            hb_init_bool(&groups[g].sense, false);
        }
    }

    b->num_threads = num_threads;
    b->group_size  = group_size;
    b->instance_id = hb_fetch_add_u64_rlx(&counter, 1);
    b->spin_iters  = spin_iters;
    hb_init_size(&b->root_count, b->num_groups);
    hb_init_bool(&b->root_sense, false);
    return 0;
}

static void hierarchical_barrier_destroy(hierarchical_barrier_t * b) {
    if (!b) {
        return;
    }
    if (b->numa) {
        barrier_numa_groups_release(b->numa);
        b->numa = NULL;
    }
    if (b->groups) {
        hb_aligned_free_groups(b->groups);
        b->groups = NULL;
    }
}

static void barrier_wait_for_sense(hb_atomic_bool_t * sense, bool expected, int spin_iters) {
    for (int i = 0; i < spin_iters; ++i) {
        if (hb_load_bool_acq(sense) == expected) {
            return;
        }
        hb_cpu_relax();
    }
    while (hb_load_bool_acq(sense) != expected) {
        hb_thread_yield();
        hb_cpu_relax();
    }
}

static inline void hierarchical_barrier_arrive_and_wait(hierarchical_barrier_t * b, size_t tid) {
    static HB_THREAD_LOCAL const hierarchical_barrier_t * last_b = NULL;
    static HB_THREAD_LOCAL uint64_t last_instance_id = 0;
    static HB_THREAD_LOCAL bool local_sense = false;
    static HB_THREAD_LOCAL barrier_group_node_t * local_group = NULL;

    if (last_b != b || last_instance_id != b->instance_id) {
        last_b = b;
        last_instance_id = b->instance_id;
        local_sense = false;
        if (b->numa) {
            const int node = b->numa->node_for_thread((int) tid, (int) b->num_threads);
            local_group = b->numa->groups[node];
        } else {
            local_group = &b->groups[tid / b->group_size];
        }
    }

    local_sense = !local_sense;
    barrier_group_node_t * group = local_group;

    size_t prev = hb_fetch_sub_size(&group->count, 1);
    if (prev == 1) {
        hb_store_size_rlx(&group->count, group->size);

        size_t root_prev = hb_fetch_sub_size(&b->root_count, 1);
        if (root_prev == 1) {
            hb_store_size_rlx(&b->root_count, b->num_groups);
            hb_store_bool_rel(&b->root_sense, local_sense);
        } else {
            barrier_wait_for_sense(&b->root_sense, local_sense, b->spin_iters);
        }

        hb_store_bool_rel(&group->sense, local_sense);
    } else {
        barrier_wait_for_sense(&group->sense, local_sense, b->spin_iters);
    }
}

#ifndef __cplusplus
#ifndef static_assert
#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201100L)
#define static_assert(cond, msg) _Static_assert(cond, msg)
#else
#define static_assert(cond, msg) struct global_scope_noop_trick
#endif
#endif
#endif // __cplusplus

void ggml_barrier_init_numa(void * ptr, size_t num_threads, int batch_size, const struct ggml_barrier_numa * numa) {
    static_assert(sizeof(hierarchical_barrier_t) <= GGML_BARRIER_SIZE, "Adjust GGML_BARRIER_SIZE to be >= sizeof(hierarchical_barrier_t)");
    static_assert(CACHE_LINE_SIZE <= GGML_BARRIER_ALIGN, "Adjust GGML_BARRIER_ALIGN to match CACHE_LINE_SIZE");
    if (!ptr || num_threads == 0) {
        fprintf(stderr, "ggml_barrier_init: invalid barrier or thread count\n");
        abort();
    }
    hierarchical_barrier_t * barrier = (hierarchical_barrier_t *) ptr;
    memset(barrier, 0, sizeof(*barrier));
    if (numa && num_threads > 1) {
        if (hierarchical_barrier_init(barrier, num_threads, batch_size, 0, 0, numa) == 0) {
            return;
        }
        if (hb_exchange_size_acq_rel(&g_numa_setup_warned, 1) == 0) {
            fprintf(stderr, "ggml_barrier_init: NUMA group setup failed; using standard hierarchical grouping\n");
        }
    }
    if (hierarchical_barrier_init(barrier, num_threads, batch_size, 0, 0, NULL) != 0) {
        fprintf(stderr, "ggml_barrier_init: failed to allocate barrier groups\n");
        abort();
    }
}

void ggml_barrier_init(void * ptr, size_t num_threads, int batch_size) {
    ggml_barrier_init_numa(ptr, num_threads, batch_size, NULL);
}

void ggml_barrier_destroy(void * ptr) {
    hierarchical_barrier_t * barrier = (hierarchical_barrier_t *)ptr;
    hierarchical_barrier_destroy(barrier);
}

void ggml_barrier_arrive_and_wait(void * ptr, size_t tid) {
    hierarchical_barrier_t * barrier = (hierarchical_barrier_t *)ptr;
    hierarchical_barrier_arrive_and_wait(barrier, tid);
}
