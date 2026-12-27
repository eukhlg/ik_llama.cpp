// Compare owned rows with the same graphs run before NUMA initialization.
#undef NDEBUG
#include "ggml-backend.h"
#include "ggml-numa-impl.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

struct shape {
    int width, cols, threads;
    ggml_type type;
};

static void fill(ggml_tensor * t, unsigned seed) {
    std::vector<float> row(t->ne[0]);
    for (int64_t i = 0; i < t->ne[1]; ++i) {
        for (auto & x : row) {
            seed = seed*1664525u + 1013904223u;
            x = (int(seed >> 24) - 128)*0.001f;
        }
        void * dst = (char *)t->data + i*t->nb[1];
        if (t->type == GGML_TYPE_F32) {
            memcpy(dst, row.data(), t->nb[1]);
        } else if (t->type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(row.data(), (ggml_fp16_t *)dst, t->ne[0]);
        } else {
            assert(ggml_quantize_chunk(t->type, row.data(), dst, 0, 1, t->ne[0], nullptr, nullptr) == t->nb[1]);
        }
    }
}

static std::vector<float> run(ggml_backend_t cpu, shape s, bool shard) {
    ggml_context * ctx = ggml_init({192u << 20, nullptr, false});
    assert(ctx);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, s.type, s.width, s.cols);
    fill(x, 17);
    ggml_tensor * w[2];
    const int nodes = ggml_numa_node_count();
    std::vector<uint8_t> owned[2][GGML_NUMA_MAX_NODES];
    for (int i = 0; i < 2; ++i) {
        w[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, s.width, 768);
        fill(w[i], 31 + i);
        if (shard) {
            void * copies[GGML_NUMA_MAX_NODES] = {};
            for (int n = 0; n < nodes; ++n) {
                if (s.cols == 1024) {
                    // Direct placement uses one address for all owners.
                    copies[n] = w[i]->data;
                } else {
                    int64_t lo, hi;
                    ggml_numa_owner_rows(w[i]->ne[1], n, nodes, &lo, &hi);
                    const size_t row = w[i]->nb[1];
                    owned[i][n].resize(ggml_nbytes(w[i]));
                    memcpy(owned[i][n].data() + lo*row, (char *)w[i]->data + lo*row, (hi-lo)*row);
                    copies[n] = owned[i][n].data();
                }
            }
            if (s.cols != 1024) memset(w[i]->data, 0, ggml_nbytes(w[i]));
            ggml_numa_tensor_set_copies(w[i], copies);
            ggml_numa_tensor_set_shard_unit(w[i], 768);
        }
    }

    auto * graph = ggml_new_graph(ctx);
    ggml_tensor * outputs[] = {
        ggml_mul_mat(ctx, w[0], x),
        ggml_mul_mat(ctx, w[1], x),
        s.type == GGML_TYPE_F32 ? ggml_fused_up_gate(ctx, w[0], w[1], x, GGML_UNARY_OP_SILU) : nullptr,
    };
    for (auto * t : outputs) {
        if (t) ggml_build_forward_expand(graph, t);
    }
    if (shard && s.threads <= nodes) s.threads = 2*nodes + 1;
    ggml_backend_cpu_set_n_threads(cpu, s.threads);
    assert(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> result;
    for (auto * t : outputs) {
        if (t) result.insert(result.end(), (float *)t->data, (float *)t->data + ggml_nelements(t));
    }
    if (shard && s.cols == 1024 && s.type == GGML_TYPE_F32) {
        auto plan = ggml_graph_plan(graph, s.threads);
        assert(plan.numa_input_size >= GGML_NUMA_INPUT_MIN);
        ggml_numa_inputs inputs = {};
        std::vector<uint8_t> work(plan.work_size);
        plan.work_data = work.data();
        auto check = [&]() {
            for (auto * t : outputs) memset(t->data, 0, ggml_nbytes(t));
            assert(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
            size_t offset = 0;
            for (auto * t : outputs) {
                assert(memcmp(result.data() + offset, t->data, ggml_nbytes(t)) == 0);
                offset += ggml_nelements(t);
            }
        };

        // Fail the last allocation and verify the shared fallback.
        ggml_numa_inputs_prepare(&inputs, &plan, [](size_t size, int node) -> void * {
            return node == ggml_numa_node_count() - 1 ? nullptr : ggml_numa_alloc(size, node);
        });
        assert(!plan.numa_inputs && !inputs.size);
        for (auto * ptr : inputs.data) assert(!ptr);
        check();

        // Every node must produce exactly the bytes left by the shared run.
        ggml_numa_inputs_prepare(&inputs, &plan, ggml_numa_alloc);
        assert(plan.numa_inputs == &inputs && inputs.size == plan.numa_input_size);
        assert(inputs.copy == (strcmp(getenv("GGML_NUMA_INPUT_MODE"), "copy") == 0));
        for (int n = 0; n < nodes; ++n) memset(inputs.data[n], n + 1, inputs.size);
        check();
        for (int n = 0; n < nodes; ++n) assert(memcmp(inputs.data[n], work.data(), inputs.size) == 0);
        ggml_numa_inputs_free(&inputs);
    }
    if (shard) {
        for (auto * t : w) ggml_numa_tensor_clear_copies(t);
    }
    ggml_free(ctx);
    return result;
}

int main() {
    const shape cases[] = {
        { 2560,    1, 3, GGML_TYPE_F32  },
        { 2560,    7, 5, GGML_TYPE_F16  },
        { 2560,   33, 3, GGML_TYPE_Q8_0 },
        { 8192, 1024, 5, GGML_TYPE_F16  },
        {25600, 1024, 3, GGML_TYPE_F32  },
        { 2560,   33, 5, GGML_TYPE_F32  },
        { 8192, 1024, 5, GGML_TYPE_Q8_0 },
    };
    auto cpu = ggml_backend_cpu_init();
    assert(cpu);
    std::vector<std::vector<float>> reference;
    for (auto s : cases) reference.push_back(run(cpu, { s.width, s.cols, 1, s.type }, false));
    ggml_numa_init(GGML_NUMA_STRATEGY_SHARD);
    if (!ggml_numa_shard_active()) {
        ggml_backend_free(cpu);
        puts("test-numa-buffers: skipped, needs at least two NUMA nodes");
        return 77;
    }
    for (const char * mode : { "copy", "convert" }) {
        assert(setenv("GGML_NUMA_INPUT_MODE", mode, 1) == 0);
        int i = 0;
        for (auto s : cases) {
            auto result = run(cpu, s, true);
            const auto & expected = reference[i++];
            assert(result.size() == expected.size());
            assert(memcmp(result.data(), expected.data(), result.size()*sizeof(float)) == 0);
        }
    }
    ggml_backend_free(cpu);
    puts("test-numa-buffers: OK");
}
