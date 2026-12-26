//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#ifdef GGML_NUMA_MIRROR
#include "ggml-numa-mirror-impl.h"
#include "ggml-numa-impl.h"
#include "ggml-impl.h"

#if GGML_USE_IQK_MULMAT
#include "iqk/iqk_mul_mat.h"

int ggml_numa_mirror_mul_mat(struct ggml_tensor * dst, enum ggml_type input_type, const void * input,
        size_t input_nb1, size_t input_nb2, size_t input_nb3, int ith, int nth,
        const struct iqk_exact_cols * exact_cols) {
    if (!ggml_numa_mirror_active()) {
        return -1;
    }
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    GGML_TENSOR_BINARY_OP_LOCALS
    const void * data = ggml_numa_tensor_data(src0, ggml_numa_node_for_thread(ith, nth));
    return iqk_mul_mat_4d(ne01, ne11, ne00,
            ne02, ne03, ne12, ne13, nb02, nb03, input_nb2, input_nb3,
            nb2/sizeof(float), nb3/sizeof(float), src0->type, data, nb01,
            input_type, input, input_nb1, (float *) dst->data,
            nb1/sizeof(float), ith, nth, exact_cols);
}

int ggml_numa_mirror_dense_up_gate(struct ggml_tensor * dst, enum ggml_type vec_dot_type,
        const void * wdata, int ith, int nth) {
    if (!ggml_numa_mirror_active()) {
        return -1;
    }
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[2];
    GGML_TENSOR_BINARY_OP_LOCALS
    const int node = ggml_numa_node_for_thread(ith, nth);
    const float limit = *(const float *)(dst->op_params + 1);
    const float situ_beta = *(const float *)(dst->op_params + 2);
    const float situ_beta_linear = *(const float *)(dst->op_params + 3);
    return iqk_moe_fused_up_gate(ne01, ne11, ne00, ne11, dst->op_params[0],
            src0->type, ggml_numa_tensor_data(src0, node), ggml_numa_tensor_data(dst->src[1], node), nb01,
            vec_dot_type, wdata, ggml_row_size(vec_dot_type, ne10),
            NULL, NULL,
            (float *) dst->data, nb1, nb2,
            NULL, limit, situ_beta, situ_beta_linear, ith, nth, NULL, NULL);
}
#else
// ggml_numa_init rejects --numa mirror in this build
int ggml_numa_mirror_mul_mat(struct ggml_tensor * dst, enum ggml_type type, const void * data,
        size_t nb1, size_t nb2, size_t nb3, int ith, int nth, const struct iqk_exact_cols * cols) {
    GGML_UNUSED(dst); GGML_UNUSED(type); GGML_UNUSED(data); GGML_UNUSED(nb1); GGML_UNUSED(nb2); GGML_UNUSED(nb3);
    GGML_UNUSED(ith); GGML_UNUSED(nth); GGML_UNUSED(cols);
    return -1;
}
int ggml_numa_mirror_dense_up_gate(struct ggml_tensor * dst, enum ggml_type type, const void * data, int ith, int nth) {
    GGML_UNUSED(dst); GGML_UNUSED(type); GGML_UNUSED(data); GGML_UNUSED(ith); GGML_UNUSED(nth);
    return -1;
}
#endif

#endif // GGML_NUMA_MIRROR
