//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>

// --numa mirror: a full copy of the weights on every node. Everything else (thread placement, KV copies, recurrent
// state, barrier) is shared with --numa shard, see ggml-numa-impl.h. Not part of the installed API.

struct iqk_exact_cols;

#ifdef GGML_NUMA_MIRROR

#ifdef __cplusplus
extern "C" {
#endif

bool ggml_numa_mirror_active(void); // strategy MIRROR on two or more nodes

// The ordinary split between all workers, each reading the weights from its own node. Return -1 when --numa mirror
// is not active (the caller makes its ordinary IQK call), otherwise the result of the IQK call.
int ggml_numa_mirror_mul_mat(struct ggml_tensor * dst, enum ggml_type type, const void * data,
        size_t nb1, size_t nb2, size_t nb3, int ith, int nth, const struct iqk_exact_cols * cols);
int ggml_numa_mirror_dense_up_gate(struct ggml_tensor * dst, enum ggml_type type, const void * data, int ith, int nth);

#ifdef __cplusplus
}
#endif

#else // !GGML_NUMA_MIRROR

static inline bool ggml_numa_mirror_active(void) { return false; }
static inline int ggml_numa_mirror_mul_mat(struct ggml_tensor * dst, enum ggml_type type, const void * data,
        size_t nb1, size_t nb2, size_t nb3, int ith, int nth, const struct iqk_exact_cols * cols) {
    (void) dst; (void) type; (void) data; (void) nb1; (void) nb2; (void) nb3; (void) ith; (void) nth; (void) cols;
    return -1;
}
static inline int ggml_numa_mirror_dense_up_gate(struct ggml_tensor * dst, enum ggml_type type, const void * data, int ith, int nth) {
    (void) dst; (void) type; (void) data; (void) ith; (void) nth;
    return -1;
}

#endif // GGML_NUMA_MIRROR
