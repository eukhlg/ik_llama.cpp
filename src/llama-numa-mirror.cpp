//
// Copyright (C) 2023-2025 The llama.cpp authors
// Copyright (C) 2024-2025 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#ifdef GGML_NUMA_MIRROR
#include "llama-numa.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-numa.h"
#include "ggml-backend.h"

#include <cerrno>
#include <cstring>
#include <vector>

// --numa mirror: every node has a full copy of the host weight buffers, with the layout of the original. Node 0's
// copy is the original buffer. KV cache, recurrent state and checkpoints are placed as with --numa shard.

#if defined(__linux__)
// Before loading, nothing is populated yet; after it, only the copies are missing.
static bool check_memory(const llama_model & model, bool before_load) {
    size_t total = 0;
    for (auto buf : model.bufs) {
        if (buf && ggml_backend_buffer_is_host(buf)) {
            total += ggml_backend_buffer_get_size(buf);
        }
    }
    const int    n_nodes  = ggml_numa_node_count();
    const size_t margin   = 2ull << 30;
    const size_t required = total * (size_t) (before_load ? n_nodes : n_nodes - 1);
    const size_t avail    = llama_numa_available_ram();
    LLAMA_LOG_INFO("%s: NUMA mirror: host weights %.2f GiB on each of %d nodes, %.2f GiB to allocate, %.2f GiB available\n",
            __func__, total/1073741824.0, n_nodes, required/1073741824.0, avail/1073741824.0);
    if (avail && required + margin > avail) {
        LLAMA_LOG_ERROR("%s: NUMA mirror: need %.2f GiB + 2 GiB margin, %.2f GiB available\n",
                __func__, required/1073741824.0, avail/1073741824.0);
        return false;
    }
    for (int n = before_load ? 0 : 1; n < n_nodes; ++n) {
        const size_t node_avail = llama_numa_node_available(n);
        if (node_avail && total + margin > node_avail) {
            LLAMA_LOG_ERROR("%s: NUMA mirror: node %d needs %.2f GiB + 2 GiB margin, %.2f GiB available\n",
                    __func__, n, total/1073741824.0, node_avail/1073741824.0);
            return false;
        }
    }
    return true;
}

bool llama_numa_mirror_prepare_weight_load(const llama_model & model) {
    if (!check_memory(model, true)) {
        return false;
    }
    const size_t page = ggml_numa_page_size();
    for (auto buf : model.bufs) {
        // other host buffers keep the placement of their backend
        if (!buf || ggml_backend_buffer_get_type(buf) != ggml_backend_cpu_buffer_type()) {
            continue;
        }
        const size_t base = (size_t) ggml_backend_buffer_get_base(buf);
        const size_t a = GGML_PAD(base, page);
        const size_t b = (base + ggml_backend_buffer_get_size(buf)) / page * page;
        if (base && a < b && !ggml_numa_bind_load((void *) a, b - a, 0)) {
            LLAMA_LOG_ERROR("%s: NUMA mirror: binding a weight buffer to node 0 failed: %s\n", __func__, strerror(errno));
            return false;
        }
    }
    return true;
}

bool llama_numa_mirror_place_weights(const llama_model & model) {
    if (!check_memory(model, false)) {
        return false;
    }
    const int     n_nodes = ggml_numa_node_count();
    const int64_t t_start = ggml_time_us();
    auto free_copies = [&]() {
        for (auto & mb : model.numa_copy_bufs) {
            for (int n = 1; n < n_nodes; ++n) ggml_numa_free(mb.node_base[n], mb.size);
        }
        model.numa_copy_bufs.clear();
    };
    for (auto buf : model.bufs) {
        if (!buf || !ggml_backend_buffer_is_host(buf) || ggml_backend_buffer_get_size(buf) == 0) {
            continue;
        }
        char * base = (char *) ggml_backend_buffer_get_base(buf);
        if (!base || ggml_backend_buffer_is_multi_buffer(buf)) {
            LLAMA_LOG_ERROR("%s: NUMA mirror: unsupported weight buffer %s\n", __func__, ggml_backend_buffer_name(buf));
            free_copies();
            return false;
        }
        // Registered before the copies are allocated: ~llama_model frees them, also after an exception.
        model.numa_copy_bufs.push_back({ buf, ggml_backend_buffer_get_size(buf), std::vector<void *>(n_nodes, nullptr) });
        auto & mb = model.numa_copy_bufs.back();
        mb.node_base[0] = base;
        llama_numa_move_report moves;
        llama_numa_bind_parallel(base, mb.size, 0, moves);
        llama_numa_report_moves(__func__, "a weight buffer", moves);
        for (int n = 1; n < n_nodes; ++n) {
            mb.node_base[n] = llama_numa_copy_to_node(base, mb.size, n);
            if (!mb.node_base[n]) {
                LLAMA_LOG_ERROR("%s: NUMA mirror: could not allocate %.2f GiB on node %d\n",
                        __func__, mb.size/1073741824.0, n);
                free_copies();
                return false;
            }
        }
    }

    int n_copied = 0;
    auto set_copies = [&](ggml_tensor * t) {
        if (!t->data || t->view_src || !t->buffer) {
            return;
        }
        for (const auto & mb : model.numa_copy_bufs) {
            if (mb.buf != t->buffer) {
                continue;
            }
            const size_t offs = (const char *) t->data - (const char *) mb.node_base[0];
            void * node_data[GGML_NUMA_MAX_NODES] = { nullptr };
            for (int n = 0; n < n_nodes; ++n) {
                node_data[n] = (char *) mb.node_base[n] + offs;
            }
            ggml_numa_tensor_set_copies(t, node_data);
            ++n_copied;
            return;
        }
    };
    for (struct ggml_context * ctx : model.ctxs) {
        for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            set_copies(t);
        }
    }
    // the requantized output head (-mtprot) is created outside model.ctxs
    if (model.output_mtp_ptr) {
        set_copies(model.output_mtp_ptr.get());
    }
    LLAMA_LOG_INFO("%s: NUMA mirror: %d weight tensors copied to %d nodes in %.1f s\n",
            __func__, n_copied, n_nodes, (ggml_time_us() - t_start)*1e-6);
    return true;
}
#else
bool llama_numa_mirror_prepare_weight_load(const llama_model & model) {
    GGML_UNUSED(model);
    LLAMA_LOG_ERROR("%s: --numa mirror is only supported on Linux\n", __func__);
    return false;
}
bool llama_numa_mirror_place_weights(const llama_model & model) {
    GGML_UNUSED(model);
    LLAMA_LOG_ERROR("%s: --numa mirror is only supported on Linux\n", __func__);
    return false;
}
#endif

#endif // GGML_NUMA_MIRROR
