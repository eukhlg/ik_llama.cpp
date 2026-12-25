// --numa tp building blocks. Needs exactly two NUMA nodes, skipped otherwise.

#undef NDEBUG
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-numa.h"
#include "ggml-numa-tp.h"

#include <cassert>
#include <cstdio>
#include <cstring>

static void test_rank_memory() {
    printf("rank memory\n");
    for (int i = 0; i < 20; ++i) {
        for (int r = 0; r < 2; ++r) {
            auto buft = ggml_backend_numa_rank_buffer_type(r);
            assert(ggml_backend_buft_numa_rank(buft) == r && !ggml_backend_buft_is_host(buft));
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, (3u << 20) + 5);
            assert(buf);
            ggml_backend_buffer_clear(buf, 0x5a);
            assert(((char *) ggml_backend_buffer_get_base(buf))[3u << 20] == 0x5a);
            ggml_backend_buffer_free(buf);
        }
    }

    // parents have no storage, each rank has one buffer with its partitions
    ggml_context * ctx = ggml_init({ggml_tensor_overhead()*8, nullptr, true});
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 10);
    ggml_tensor * part[2] = { ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 4), ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 6) };
    ggml_split_tensor_t split = {2, 1, w, part};
    size_t size[2];
    assert(!ggml_backend_numa_split_plan(ctx, size)); // no partition yet
    w->extra = &split;
    assert(ggml_backend_numa_split_plan(ctx, size) && size[0] == 4*256 && size[1] == 6*256);
    ggml_backend_buffer_t buf = ggml_backend_numa_split_alloc_ctx_tensors(ctx);
    assert(buf && ggml_backend_buffer_is_numa_split(w->buffer));
    for (int r = 0; r < 2; ++r) {
        assert(ggml_backend_buft_numa_rank(ggml_backend_buffer_get_type(part[r]->buffer)) == r);
        assert(ggml_backend_buffer_get_size(part[r]->buffer) == size[r]);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    ggml_free(ggml_init({0, nullptr, false}));
    ggml_numa_init(GGML_NUMA_STRATEGY_TP);
    if (!ggml_numa_tp_active()) {
        printf("test-numa-tp: rank tests skipped, they need two NUMA nodes\n");
        return 77;
    }
    test_rank_memory();
    printf("test-numa-tp: ok\n");
    return 0;
}
