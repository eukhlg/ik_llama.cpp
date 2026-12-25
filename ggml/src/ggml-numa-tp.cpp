//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
#ifdef GGML_NUMA_SHARD

#include "ggml-numa-tp.h"
#include "ggml-numa.h"
#include "ggml-numa-impl.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__gnu_linux__)
#include <pthread.h>
#include <sched.h>
#endif

bool ggml_numa_tp_active() { return ggml_numa_tp_enabled(); }

static constexpr int    N_RANKS = GGML_NUMA_TP_RANKS;
static constexpr size_t ALIGN   = 64;

// ---------------------------------------------------------------------------------------------- thread placement

static void pin_to(int cpu) {
#if defined(__gnu_linux__)
    if (cpu < 0 || cpu >= CPU_SETSIZE) return;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
#else
    (void) cpu;
#endif
}

// ----------------------------------------------------------------------------------------------- rank memory

struct rank_buft_context {
    int rank;
    std::string name;
};

GGML_CALL static const char * rank_buft_name(ggml_backend_buffer_type_t buft) {
    return ((rank_buft_context *) buft->context)->name.c_str();
}

int ggml_backend_buft_numa_rank(ggml_backend_buffer_type_t buft) {
    return buft && buft->iface.get_name == rank_buft_name ? ((rank_buft_context *) buft->context)->rank : -1;
}

GGML_CALL static const char * rank_buffer_name(ggml_backend_buffer_t buffer) { return rank_buft_name(buffer->buft); }
GGML_CALL static void rank_buffer_free(ggml_backend_buffer_t buffer) { ggml_numa_free(buffer->context, buffer->size); }
GGML_CALL static void * rank_buffer_base(ggml_backend_buffer_t buffer) { return buffer->context; }

GGML_CALL static void rank_buffer_memset_tensor(ggml_backend_buffer_t, ggml_tensor * t, uint8_t value, size_t offset, size_t size) {
    memset((char *) t->data + offset, value, size);
}
GGML_CALL static void rank_buffer_set_tensor(ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t offset, size_t size) {
    memcpy((char *) t->data + offset, data, size);
}
GGML_CALL static void rank_buffer_get_tensor(ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t offset, size_t size) {
    memcpy(data, (const char *) t->data + offset, size);
}
GGML_CALL static bool rank_buffer_cpy_tensor(ggml_backend_buffer_t, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_host(src->buffer) || ggml_backend_buft_numa_rank(src->buffer->buft) >= 0) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;
}
GGML_CALL static void rank_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    memset(buffer->context, value, buffer->size);
}

static ggml_backend_buffer_i rank_buffer_i = {
    /* .get_name      = */ rank_buffer_name,
    /* .free_buffer   = */ rank_buffer_free,
    /* .get_base      = */ rank_buffer_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ rank_buffer_memset_tensor,
    /* .set_tensor    = */ rank_buffer_set_tensor,
    /* .get_tensor    = */ rank_buffer_get_tensor,
    /* .cpy_tensor    = */ rank_buffer_cpy_tensor,
    /* .clear         = */ rank_buffer_clear,
    /* .reset         = */ nullptr,
};

// Fault the pages in on the rank's CPUs. The binding already decides where the data goes, but page tables
// follow the thread that touches a page first.
static void prefault(int rank, void * data, size_t size) {
    int ids[GGML_NUMA_MAX_CPUS];
    const int n_cpu = ggml_numa_rank_cpus(rank, ids, GGML_NUMA_MAX_CPUS);
    const size_t page = ggml_numa_page_size();
    const int n = (int) std::min<size_t>(std::max(1, n_cpu), (size + (64u << 20) - 1) >> 26);
    std::vector<std::thread> workers;
    for (int i = 0; i < n; ++i) {
        workers.emplace_back([=] {
            if (n_cpu > 0) pin_to(ids[i % n_cpu]);
            volatile char * p = (volatile char *) data;
            for (size_t o = size / page * i / n * page, e = i == n - 1 ? size : size / page * (i + 1) / n * page; o < e; o += page) p[o] = 0;
        });
    }
    for (auto & w : workers) w.join();
}

GGML_CALL static ggml_backend_buffer_t rank_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    const int rank = ggml_backend_buft_numa_rank(buft);
    size = std::max<size_t>(size, 1);
    void * data = ggml_numa_alloc(size, rank);
    if (!data) {
        fprintf(stderr, "%s: failed to allocate %zu bytes for NUMA rank %d (node %d)\n", __func__, size, rank, ggml_numa_node_id(rank));
        return nullptr;
    }
    prefault(rank, data, size);
    return ggml_backend_buffer_init(buft, rank_buffer_i, data, size);
}
GGML_CALL static size_t rank_buft_alignment(ggml_backend_buffer_type_t) { return ALIGN; }
GGML_CALL static bool rank_buft_is_host(ggml_backend_buffer_type_t) { return false; }

ggml_backend_buffer_type_t ggml_backend_numa_rank_buffer_type(int rank) {
    static ggml_backend_buffer_type types[N_RANKS] = {};
    static const bool init = [] {
        for (int r = 0; r < N_RANKS; ++r) {
            types[r] = {
                /* .iface = */ {
                    /* .get_name       = */ rank_buft_name,
                    /* .alloc_buffer   = */ rank_buft_alloc,
                    /* .get_alignment  = */ rank_buft_alignment,
                    /* .get_max_size   = */ nullptr,
                    /* .get_alloc_size = */ nullptr,
                    /* .is_host        = */ rank_buft_is_host,
                },
                /* .context = */ new rank_buft_context{r, "NUMA" + std::to_string(r)},
            };
        }
        return true;
    }();
    (void) init;
    GGML_ASSERT(rank >= 0 && rank < N_RANKS);
    return &types[rank];
}

// ----------------------------------------------------------------------------- partitioned tensors (parents)

struct split_buffer_context {
    ggml_backend_buffer_t rank[N_RANKS] = {nullptr, nullptr};
};

GGML_CALL static const char * split_buft_name(ggml_backend_buffer_type_t) { return "NUMA_TP"; }
GGML_CALL static const char * split_buffer_name(ggml_backend_buffer_t) { return "NUMA_TP"; }
bool ggml_backend_buffer_is_numa_split(ggml_backend_buffer_t buffer) {
    return buffer && buffer->iface.get_name == split_buffer_name;
}
GGML_CALL static void split_buffer_free(ggml_backend_buffer_t buffer) {
    auto ctx = (split_buffer_context *) buffer->context;
    for (auto b : ctx->rank) if (b) ggml_backend_buffer_free(b);
    delete ctx;
}
// parents have no storage: the address only satisfies the allocator and is never read
GGML_CALL static void * split_buffer_base(ggml_backend_buffer_t) { return (void *) 0x1000; }

GGML_CALL static void split_buffer_set_tensor(ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0 && size == ggml_nbytes(t) && "partitioned tensors are set as a whole");
    ggml_numa_tp_load(t, [data](void * dst, size_t o, size_t n) { memcpy(dst, (const char *) data + o, n); }, 1u << 20);
}
GGML_CALL static void split_buffer_get_tensor(ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t offset, size_t size) {
    if (offset == 0 && size == ggml_nbytes(t)) {
        ggml_numa_tp_gather(t, data);
        return;
    }
    std::vector<char> all(ggml_nbytes(t));
    GGML_ASSERT(offset + size <= all.size());
    ggml_numa_tp_gather(t, all.data());
    memcpy(data, all.data() + offset, size);
}
GGML_CALL static void split_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    for (auto b : ((split_buffer_context *) buffer->context)->rank) if (b) ggml_backend_buffer_clear(b, value);
}

static ggml_backend_buffer_i split_buffer_i = {
    /* .get_name      = */ split_buffer_name,
    /* .free_buffer   = */ split_buffer_free,
    /* .get_base      = */ split_buffer_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ nullptr,
    /* .set_tensor    = */ split_buffer_set_tensor,
    /* .get_tensor    = */ split_buffer_get_tensor,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ split_buffer_clear,
    /* .reset         = */ nullptr,
};

GGML_CALL static ggml_backend_buffer_t split_buft_alloc(ggml_backend_buffer_type_t, size_t) {
    GGML_ABORT("NUMA_TP buffers are allocated per context (ggml_backend_numa_split_alloc_ctx_tensors)");
}
GGML_CALL static size_t split_buft_alignment(ggml_backend_buffer_type_t) { return ALIGN; }
GGML_CALL static bool split_buft_is_host(ggml_backend_buffer_type_t) { return false; }

ggml_backend_buffer_type_t ggml_backend_numa_split_buffer_type() {
    static ggml_backend_buffer_type type = {
        /* .iface = */ {
            /* .get_name       = */ split_buft_name,
            /* .alloc_buffer   = */ split_buft_alloc,
            /* .get_alignment  = */ split_buft_alignment,
            /* .get_max_size   = */ nullptr,
            /* .get_alloc_size = */ nullptr,
            /* .is_host        = */ split_buft_is_host,
        },
        /* .context = */ nullptr,
    };
    return &type;
}

// calls fn(rank tensor, rank) for the partitions listed by the parents of ctx
template <typename F> static bool for_each_partition(const ggml_context * ctx, F && fn) {
    std::vector<const ggml_tensor *> parts;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (!t->extra) continue;
        auto s = (const ggml_split_tensor_t *) t->extra;
        if (s->n_device != N_RANKS) {
            fprintf(stderr, "NUMA TP: %s is split for %d devices\n", t->name, s->n_device);
            return false;
        }
        for (int r = 0; r < N_RANKS; ++r) {
            if (!s->splits[r]) continue;
            parts.push_back(s->splits[r]);
            fn(s->splits[r], r);
        }
    }
    std::sort(parts.begin(), parts.end());
    if (std::adjacent_find(parts.begin(), parts.end()) != parts.end()) {
        fprintf(stderr, "NUMA TP: a rank tensor belongs to two parents\n");
        return false;
    }
    bool ok = true;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->extra || t->view_src || std::binary_search(parts.begin(), parts.end(), (const ggml_tensor *) t)) continue;
        fprintf(stderr, "NUMA TP: tensor %s has no partition for two CPU ranks\n", t->name);
        ok = false;
    }
    return ok;
}

bool ggml_backend_numa_split_plan(const ggml_context * ctx, size_t size[N_RANKS]) {
    for (int r = 0; r < N_RANKS; ++r) size[r] = 0;
    bool overflow = false;
    const bool ok = for_each_partition(ctx, [&](const ggml_tensor * t, int r) {
        const size_t n = GGML_PAD(ggml_nbytes(t), ALIGN);
        overflow |= n < ggml_nbytes(t) || size[r] > SIZE_MAX - n;
        size[r] += n;
    });
    if (overflow) fprintf(stderr, "NUMA TP: rank buffer size overflows\n");
    return ok && !overflow;
}

ggml_backend_buffer_t ggml_backend_numa_split_alloc_ctx_tensors(ggml_context * ctx) {
    size_t size[N_RANKS];
    if (!ggml_backend_numa_split_plan(ctx, size)) return nullptr;

    std::unique_ptr<split_buffer_context> bctx(new split_buffer_context);
    size_t total = 0;
    for (int r = 0; r < N_RANKS; ++r) {
        if (size[r] == 0) continue;
        bctx->rank[r] = ggml_backend_buft_alloc_buffer(ggml_backend_numa_rank_buffer_type(r), size[r]);
        if (!bctx->rank[r]) {
            for (auto b : bctx->rank) if (b) ggml_backend_buffer_free(b);
            return nullptr;
        }
        ggml_backend_buffer_set_usage(bctx->rank[r], GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        total += size[r];
    }
    size_t used[N_RANKS] = {0, 0};
    for_each_partition(ctx, [&](ggml_tensor * t, int r) {
        t->buffer = bctx->rank[r];
        t->data   = (char *) ggml_backend_buffer_get_base(t->buffer) + used[r];
        used[r]  += GGML_PAD(ggml_nbytes(t), ALIGN);
    });
    ggml_backend_buffer_t buffer = ggml_backend_buffer_init(ggml_backend_numa_split_buffer_type(), split_buffer_i, bctx.release(), total);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->extra) {
            t->buffer = buffer;
            t->data   = split_buffer_base(buffer);
        }
    }
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src && !t->buffer) {
            t->buffer = t->view_src->buffer;
            t->data   = (char *) t->view_src->data + t->view_offs;
        }
    }
    return buffer;
}

// -------------------------------------------------------------------------------- cutting and joining tensors

namespace {
struct cut {                      // one piece of a row or of a slab
    int     rank;
    int64_t src, dst, n;          // elements (dim 0), rows (dim 1) or slabs (dim 2)
};
}

// Bytes of n elements inside a row, without the per-row header some types have (every rank keeps its own copy)
static size_t cut_bytes(const ggml_tensor * t, int64_t n) {
    const auto traits = ggml_internal_get_type_traits(t->type);
    return n / traits.blck_size * traits.type_size;
}

// types whose data mixes 4, 8 or 16 consecutive rows
static bool is_interleaved(ggml_type type) {
    const std::string name = ggml_type_name(type);
    const size_t pos = name.rfind("_r");
    return pos != std::string::npos && pos + 2 < name.size() && name.find_first_not_of("0123456789", pos + 2) == std::string::npos;
}

// The pieces of the split dimension, in source order per rank. Checked: they cover it once and match the ranks.
static std::vector<cut> make_cuts(const ggml_tensor * parent) {
    auto fail = [parent](const char * why) {
        return std::runtime_error(std::string("NUMA TP: cannot split ") + parent->name + " (" + ggml_type_name(parent->type) + "): " + why);
    };
    auto s = (const ggml_split_tensor_t *) parent->extra;
    if (!s || s->n_device != N_RANKS) throw fail("no partition for two ranks");
    const int dim = s->split_dim;
    const auto traits = ggml_internal_get_type_traits(parent->type);
    if (dim > 2 || parent->ne[3] != 1) throw fail("unsupported split dimension");
    if (!ggml_is_contiguous(parent)) throw fail("not contiguous");
    if (is_interleaved(parent->type)) throw fail("its rows are interleaved, use a file with the plain type");
    if (dim == 0) {
        // Every rank gets its own copy of the row header, so it must not depend on the length of the row.
        const bool shared_header = parent->type == GGML_TYPE_IQ4_KS || parent->type == GGML_TYPE_IQ5_KS ||
                                   parent->type == GGML_TYPE_IQ4_KSS || parent->type == GGML_TYPE_IQ2_KS;
        if ((traits.row_meta_size > 0 && !shared_header) ||
            ggml_row_size(parent->type, parent->ne[0]) != traits.row_meta_size + cut_bytes(parent, parent->ne[0])) {
            throw fail("the blocks of a row are not independent");
        }
    }

    std::vector<cut> cuts;
    int64_t next = 0;
    for (int r = 0; r < N_RANKS; ++r) {
        const ggml_tensor * t = s->splits[r];
        if (!t) continue;
        if (t->type != parent->type) throw fail("the rank tensor has another type");
        for (int d = 0; d < 3; ++d) {
            if (d != dim && t->ne[d] != parent->ne[d]) throw fail("the rank tensor has another shape");
        }
        if (dim < 0) {
            cuts.push_back({r, 0, 0, 1});
            continue;
        }
        cuts.push_back({r, next, 0, t->ne[dim]});
        next += t->ne[dim];
    }
    if (dim < 0) return cuts;

    std::vector<cut> sorted = cuts;
    std::sort(sorted.begin(), sorted.end(), [](const cut & a, const cut & b) { return a.src < b.src; });
    int64_t end = 0;
    for (auto & c : sorted) {
        if (c.src != end || c.n <= 0) throw fail("the ranks do not cover the tensor exactly once");
        if (dim == 0 && (c.src % traits.blck_size || c.n % traits.blck_size || c.dst % traits.blck_size)) throw fail("not a whole number of blocks");
        end += c.n;
    }
    if (end != parent->ne[dim]) throw fail("the ranks do not cover the tensor exactly once");
    return cuts;
}

size_t ggml_numa_tp_load(const ggml_tensor * parent, const ggml_numa_tp_read & read, size_t max_staging) {
    const auto cuts = make_cuts(parent);
    auto s = (const ggml_split_tensor_t *) parent->extra;
    const size_t row = parent->nb[1];

    if (s->split_dim < 0) {
        // both ranks get their own copy, read once
        const void * first = nullptr;
        for (auto & c : cuts) {
            void * dst = s->splits[c.rank]->data;
            if (first) memcpy(dst, first, ggml_nbytes(parent)); else read(dst, 0, ggml_nbytes(parent));
            first = dst;
        }
        return 0;
    }
    if (s->split_dim == 2) {
        for (auto & c : cuts) read((char *) s->splits[c.rank]->data + c.dst*parent->nb[2], c.src*parent->nb[2], c.n*parent->nb[2]);
        return 0;
    }
    if (s->split_dim == 1) {
        for (int64_t i2 = 0; i2 < parent->ne[2]; ++i2) {
            for (auto & c : cuts) {
                const ggml_tensor * t = s->splits[c.rank];
                read((char *) t->data + i2*t->nb[2] + c.dst*row, i2*parent->nb[2] + c.src*row, c.n*row);
            }
        }
        return 0;
    }
    const size_t meta = ggml_internal_get_type_traits(parent->type).row_meta_size;
    const int64_t nrows = ggml_nrows(parent);
    const int64_t step  = std::min<int64_t>(nrows, std::max<int64_t>(1, max_staging / row));
    std::vector<char> staging(step * row);
    for (int64_t ir = 0; ir < nrows; ir += step) {
        const int64_t n = std::min(step, nrows - ir);
        read(staging.data(), ir*row, n*row);
        for (auto & c : cuts) {
            const ggml_tensor * t = s->splits[c.rank];
            const size_t src = meta + cut_bytes(parent, c.src), dst = meta + cut_bytes(parent, c.dst), size = cut_bytes(parent, c.n);
            for (int64_t i = 0; i < n; ++i) {
                char * out = (char *) t->data + (ir + i)*t->nb[1];
                if (meta && c.dst == 0) memcpy(out, staging.data() + i*row, meta);
                memcpy(out + dst, staging.data() + i*row + src, size);
            }
        }
    }
    return staging.size();
}

void ggml_numa_tp_gather(const ggml_tensor * parent, void * dst) {
    const auto cuts = make_cuts(parent);
    auto s = (const ggml_split_tensor_t *) parent->extra;
    const size_t row = parent->nb[1];
    if (s->split_dim < 0) {
        memcpy(dst, s->splits[cuts.front().rank]->data, ggml_nbytes(parent));
        return;
    }
    const size_t meta = ggml_internal_get_type_traits(parent->type).row_meta_size;
    for (auto & c : cuts) {
        const ggml_tensor * t = s->splits[c.rank];
        if (s->split_dim == 2) {
            memcpy((char *) dst + c.src*parent->nb[2], (const char *) t->data + c.dst*parent->nb[2], c.n*parent->nb[2]);
        } else if (s->split_dim == 1) {
            for (int64_t i2 = 0; i2 < parent->ne[2]; ++i2) {
                memcpy((char *) dst + i2*parent->nb[2] + c.src*row, (const char *) t->data + i2*t->nb[2] + c.dst*row, c.n*row);
            }
        } else {
            for (int64_t ir = 0; ir < ggml_nrows(parent); ++ir) {
                const char * in = (const char *) t->data + ir*t->nb[1];
                if (meta) memcpy((char *) dst + ir*row, in, meta);
                memcpy((char *) dst + ir*row + meta + cut_bytes(parent, c.src), in + meta + cut_bytes(parent, c.dst), cut_bytes(parent, c.n));
            }
        }
    }
}

#endif
