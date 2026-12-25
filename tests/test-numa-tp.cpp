// --numa tp building blocks: cutting weights into rank tensors, rank memory, worker teams and the sum.
// The cuts run everywhere. The rest needs exactly two NUMA nodes and is skipped otherwise.

#undef NDEBUG
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-numa.h"
#include "ggml-numa-tp.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
// a parent and its two rank tensors in ordinary memory
struct cut_case {
    ggml_context * ctx;
    ggml_tensor * parent;
    ggml_tensor * part[2];
    ggml_split_tensor_t split;
    std::vector<char> source;

    cut_case(ggml_type type, int64_t n0, int64_t n1, int64_t n2, int dim, int64_t first, int64_t second) {
        ctx = ggml_init({ggml_tensor_overhead()*8 + 3*ggml_row_size(type, n0)*n1*n2 + 4096, nullptr, false});
        parent = ggml_new_tensor_3d(ctx, type, n0, n1, n2);
        for (int r = 0; r < 2; ++r) {
            int64_t ne[3] = {n0, n1, n2};
            if (dim >= 0) ne[dim] = r == 0 ? first : second;
            part[r] = ggml_new_tensor_3d(ctx, type, ne[0], ne[1], ne[2]);
            memset(part[r]->data, 0xaa, ggml_nbytes(part[r]));
        }
        split = {2, dim, parent, part};
        parent->extra = &split;

        std::vector<float> x(n0*n1*n2);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (float) ((i*7919 + 13) % 2003)/1000 - 1;
        source.resize(ggml_nbytes(parent));
        if (type == GGML_TYPE_F32) memcpy(source.data(), x.data(), source.size());
        else ggml_quantize_chunk(type, x.data(), source.data(), 0, n1*n2, n0, nullptr, nullptr);
    }
    ~cut_case() { ggml_free(ctx); }

    void load() {
        ggml_numa_tp_load(parent, [this](void * dst, size_t offset, size_t size) {
            assert(offset + size <= source.size());
            memcpy(dst, source.data() + offset, size);
        });
    }
    bool round_trip() {
        std::vector<char> joined(source.size(), 0x55);
        ggml_numa_tp_gather(parent, joined.data());
        return joined == source;
    }
    bool rejected() {
        try { load(); } catch (const std::runtime_error & e) { printf("  rejected: %s\n", e.what()); return true; }
        return false;
    }
};
}

static void test_cuts() {
    printf("rows and replicas\n");
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
        cut_case rows(type, 512, 24, 1, 1, 12, 12);
        rows.load();
        assert(rows.round_trip());
        // rank 1 holds the second half of the source, byte for byte
        assert(!memcmp(rows.part[1]->data, rows.source.data() + 12*ggml_row_size(type, 512), 12*ggml_row_size(type, 512)));

        cut_case copies(type, 512, 24, 1, -1, 0, 0);
        copies.load();
        assert(copies.round_trip() && copies.part[0]->data != copies.part[1]->data);
        assert(!memcmp(copies.part[0]->data, copies.part[1]->data, copies.source.size()));
    }

    printf("illegal cuts\n");
    assert(cut_case(GGML_TYPE_F32, 16, 8, 1, 1, 3, 4).rejected());       // does not cover the rows
    assert(cut_case(GGML_TYPE_Q8_0_R8, 128, 16, 1, 1, 8, 8).rejected()); // interleaved rows

}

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
    std::vector<float> in(640), out(640);
    for (int i = 0; i < 640; ++i) in[i] = i;
    ggml_backend_tensor_set(w, in.data(), 0, sizeof(float)*640);
    assert(((float *) part[1]->data)[0] == 4*64);
    ggml_backend_tensor_get(w, out.data(), 0, sizeof(float)*640);
    assert(in == out);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    ggml_free(ggml_init({0, nullptr, false}));
    test_cuts();

    ggml_numa_init(GGML_NUMA_STRATEGY_TP);
    if (!ggml_numa_tp_active()) {
        printf("test-numa-tp: rank tests skipped, they need two NUMA nodes\n");
        return 77;
    }
    test_rank_memory();
    printf("test-numa-tp: ok\n");
    return 0;
}
