// --numa mirror: every worker reads the weights from the copy of its own node. Identical copies must give exactly
// the result of the same graph on plain weights. With a different copy on each node, every output value must be the
// one some node's weights give, and the ops with a fixed split must show the values of all nodes. Checks MUL_MAT,
// FUSED_UP_GATE, MUL_MAT_ID, MOE_FUSED_UP_GATE (separate and merged up/gate) and GET_ROWS for teams of one and two
// workers per node and an uneven team. Needs two or more NUMA nodes; skips otherwise.

#undef NDEBUG
#include "ggml.h"
#include "ggml-numa.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

static constexpr int       K        = 1024; // columns
static constexpr int       ROWS     = 1024; // dense rows
static constexpr int       EROWS    = 128;  // rows of one expert (of one half for merged up/gate)
static constexpr int       N_EXPERT = 8;
static constexpr int       N_USED   = 2;
static constexpr int       N_TOK    = 3;
static constexpr int       N_LOOKUP = 2048; // GET_ROWS uses one worker per 128 rows
static constexpr ggml_type WTYPE    = GGML_TYPE_Q8_0;

static std::mt19937 rng(42);

static void fill_random(float * x, int64_t n) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (int64_t i = 0; i < n; ++i) x[i] = u(rng);
}

static std::vector<char> random_weight(const ggml_tensor * w) {
    std::vector<float> f((size_t) ggml_nelements(w));
    fill_random(f.data(), (int64_t) f.size());
    std::vector<char> q(ggml_nbytes(w));
    ggml_quantize_chunk(WTYPE, f.data(), q.data(), 0, ggml_nrows(w), K, nullptr, nullptr);
    return q;
}

int main() {
    // The first ggml_init initializes g_state, including its NUMA fields.
    ggml_free(ggml_init({0, nullptr, false}));
    ggml_numa_init(GGML_NUMA_STRATEGY_MIRROR);
    if (!ggml_numa_node_local_active()) {
        printf("test-numa-mirror: skipped, needs two or more NUMA nodes\n");
        return 77;
    }
    assert(!ggml_numa_shard_active());
    const int n = ggml_numa_node_count();

    ggml_context * ctx = ggml_init({(size_t) 64 << 20, nullptr, false});
    assert(ctx);

    ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N_TOK);
    ggml_tensor * xe   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, N_TOK);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_USED, N_TOK);
    ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N_LOOKUP);
    fill_random((float *) x->data,  ggml_nelements(x));
    fill_random((float *) xe->data, ggml_nelements(xe));
    for (int i = 0; i < N_USED*N_TOK; ++i) ((int32_t *) ids->data)[i]  = i % N_EXPERT;
    for (int i = 0; i < N_LOOKUP; ++i)     ((int32_t *) rows->data)[i] = (i*37) % ROWS;

    ggml_tensor * a      = ggml_new_tensor_2d(ctx, WTYPE, K, ROWS);
    ggml_tensor * b      = ggml_new_tensor_2d(ctx, WTYPE, K, ROWS);
    ggml_tensor * a_exps = ggml_new_tensor_3d(ctx, WTYPE, K, EROWS, N_EXPERT);
    ggml_tensor * b_exps = ggml_new_tensor_3d(ctx, WTYPE, K, EROWS, N_EXPERT);
    ggml_tensor * ab     = ggml_new_tensor_3d(ctx, WTYPE, K, 2*EROWS, N_EXPERT);
    const std::vector<ggml_tensor *> weights = { a, b, a_exps, b_exps, ab };

    struct op { const char * name; ggml_tensor * out; bool all_nodes; };
    const op ops[] = {
        {"mul_mat",            ggml_mul_mat(ctx, a, x),                                                true },
        {"fused_up_gate",      ggml_fused_up_gate(ctx, a, b, x, GGML_UNARY_OP_SILU),                   true },
        {"get_rows",           ggml_get_rows(ctx, a, rows),                                            true },
        {"mul_mat_id",         ggml_mul_mat_id(ctx, a_exps, xe, ids),                                  false},
        {"moe_up_gate",        ggml_moe_up_gate(ctx, a_exps, b_exps, xe, ids, GGML_UNARY_OP_SILU),     false},
        {"moe_up_gate merged", ggml_moe_up_gate(ctx, ab, nullptr, xe, ids, GGML_UNARY_OP_SILU),        false},
    };

    auto run = [&](const op & o, int nt) {
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, o.out);
        assert(ggml_graph_compute_with_ctx(ctx, gf, nt) == GGML_STATUS_SUCCESS);
        const float * d = (const float *) o.out->data;
        return std::vector<float>(d, d + ggml_nelements(o.out));
    };

    // data[k][w]: weight w of node k; node 0's copy is the original
    std::vector<std::vector<std::vector<char>>> data(n);
    for (auto & d : data) {
        for (auto * w : weights) d.push_back(random_weight(w));
    }
    // node k reads version of(k)
    auto set_copies = [&](const std::function<int(int)> & of) {
        for (size_t w = 0; w < weights.size(); ++w) {
            void * node_data[GGML_NUMA_MAX_NODES] = { nullptr };
            for (int k = 0; k < n; ++k) node_data[k] = data[of(k)][w].data();
            ggml_numa_tensor_set_copies(weights[w], node_data);
        }
    };

    bool ok = true;
    for (int nt : {n, 2*n, 2*n + 1}) {
        for (const op & o : ops) {
            // the plain result with every node's weights
            for (auto * w : weights) ggml_numa_tensor_clear_copies(w);
            std::vector<std::vector<float>> ref;
            for (int k = 0; k < n; ++k) {
                for (size_t w = 0; w < weights.size(); ++w) memcpy(weights[w]->data, data[k][w].data(), data[k][w].size());
                ref.push_back(run(o, nt));
            }
            // a read of the original instead of a copy shows as a wrong value
            for (auto * w : weights) memset(w->data, 0, ggml_nbytes(w));

            set_copies([](int) { return 0; });
            if (run(o, nt) != ref[0]) {
                fprintf(stderr, "test-numa-mirror: %s, %d threads: differs from the plain result\n", o.name, nt);
                ok = false;
            }

            set_copies([](int k) { return k; });
            const auto out = run(o, nt);
            std::vector<size_t> from(n, 0);
            size_t none = 0;
            for (size_t i = 0; i < out.size(); ++i) {
                int k = 0;
                while (k < n && out[i] != ref[k][i]) ++k;
                if (k < n) ++from[k]; else ++none;
            }
            if (none) {
                fprintf(stderr, "test-numa-mirror: %s, %d threads: %zu values from no node's weights\n", o.name, nt, none);
                ok = false;
            }
            for (int k = 0; k < n && o.all_nodes; ++k) {
                if (!from[k]) {
                    fprintf(stderr, "test-numa-mirror: %s, %d threads: no value from node %d's weights\n", o.name, nt, k);
                    ok = false;
                }
            }
        }
    }

    for (auto * w : weights) ggml_numa_tensor_clear_copies(w);
    ggml_free(ctx);
    if (!ok) return 1;
    printf("test-numa-mirror: OK on %d nodes\n", n);
    return 0;
}
