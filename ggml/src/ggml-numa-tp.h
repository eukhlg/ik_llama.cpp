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

#define GGML_NUMA_TP_RANKS 2

// --numa tp is on and the process can use exactly two nodes
GGML_API bool ggml_numa_tp_active();

// Memory of one rank, bound to its node. Not a host buffer type: the scheduler must copy and synchronize
// whenever another backend reads it. The data can still be addressed directly.
GGML_API ggml_backend_buffer_type_t ggml_backend_numa_rank_buffer_type(int rank);
// rank of a rank buffer type, -1 for any other type
GGML_API int ggml_backend_buft_numa_rank(ggml_backend_buffer_type_t buft);

#endif
