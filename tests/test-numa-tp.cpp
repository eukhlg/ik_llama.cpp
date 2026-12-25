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
