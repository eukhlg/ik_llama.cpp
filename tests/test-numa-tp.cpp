// --numa tp building blocks: cutting weights into rank tensors, rank memory, worker teams and the sum.
// The cuts run everywhere. The rest needs exactly two NUMA nodes and is skipped otherwise.

#undef NDEBUG
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-numa.h"
#include "ggml-numa-tp.h"
#include "ggml-numa-impl.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <dlfcn.h>
#include <pthread.h>
#include <csignal>
#include <sched.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

// Replaces the function of the C library, to make it fail and to count the calls.
static std::atomic<int> g_affinity_calls{0};
static std::atomic<bool> g_affinity_refused{false};
extern "C" int pthread_setaffinity_np(pthread_t thread, size_t size, const cpu_set_t * mask) noexcept {
    ++g_affinity_calls;
    if (g_affinity_refused) return EINVAL;
    static const auto next = (int (*)(pthread_t, size_t, const cpu_set_t *)) dlsym(RTLD_NEXT, "pthread_setaffinity_np");
    return next(thread, size, mask);
}

using ranges_t = std::vector<std::vector<std::pair<int, int>>>;

namespace {
// a parent and its two rank tensors in ordinary memory
struct cut_case {
    ggml_context * ctx;
    ggml_tensor * parent;
    ggml_tensor * part[2];
    ggml_split_tensor_t split;
    std::vector<char> source;
    size_t max_read = 0;

    cut_case(ggml_type type, int64_t n0, int64_t n1, int64_t n2, int dim, int64_t first, int64_t second, const ranges_t * ranges = nullptr) {
        ctx = ggml_init({ggml_tensor_overhead()*8 + 3*ggml_row_size(type, n0)*n1*n2 + 4096, nullptr, false});
        parent = ggml_new_tensor_3d(ctx, type, n0, n1, n2);
        for (int r = 0; r < 2; ++r) {
            int64_t ne[3] = {n0, n1, n2};
            if (dim >= 0) ne[dim] = r == 0 ? first : second;
            part[r] = ggml_new_tensor_3d(ctx, type, ne[0], ne[1], ne[2]);
            memset(part[r]->data, 0xaa, ggml_nbytes(part[r]));
        }
        memcpy(parent->op_params, &ranges, sizeof(ranges));
        split = {2, dim, parent, part};
        parent->extra = &split;

        std::vector<float> x(n0*n1*n2);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (float) ((i*7919 + 13) % 2003)/1000 - 1;
        source.resize(ggml_nbytes(parent));
        if (type == GGML_TYPE_F32) memcpy(source.data(), x.data(), source.size());
        else ggml_quantize_chunk(type, x.data(), source.data(), 0, n1*n2, n0, nullptr, nullptr);
    }
    ~cut_case() { ggml_free(ctx); }

    size_t load(size_t staging = 4096) {
        return ggml_numa_tp_load(parent, [this](void * dst, size_t offset, size_t size) {
            assert(offset + size <= source.size());
            max_read = std::max(max_read, size);
            memcpy(dst, source.data() + offset, size);
        }, staging);
    }
    bool round_trip() {
        std::vector<char> joined(source.size(), 0x55);
        if (!ggml_numa_tp_gather(parent, joined.data(), 0, joined.size()) || joined != source) return false;
        // any part of it, and nothing around it
        const size_t n = source.size();
        for (size_t offset : {(size_t) 0, (size_t) 1, n/3, n/2 + 5, n - 1, n}) {
            for (size_t size : {(size_t) 0, (size_t) 1, (size_t) 61, n/3, n - offset}) {
                size = std::min(size, n - offset);
                std::vector<char> part(size + 2, 0x55);
                if (!ggml_numa_tp_gather(parent, part.data() + 1, offset, size)) return false;
                if (part[0] != 0x55 || part[size + 1] != 0x55 || memcmp(part.data() + 1, source.data() + offset, size)) return false;
            }
        }
        return !ggml_numa_tp_gather(parent, joined.data(), 1, n) && !ggml_numa_tp_gather(parent, joined.data(), n + 1, 0);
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

    printf("slices of a row\n");
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_KS}) {
        for (int64_t first : {256, 768}) { // equal is not required
            cut_case c(type, 1024, 37, 1, 0, first, 1024 - first);
            const size_t row = ggml_row_size(type, 1024);
            const size_t staging = c.load(5*row + 1);
            assert(staging == 5*row && c.max_read <= 5*row);
            assert(c.round_trip());
            assert(ggml_nbytes(c.part[0]) == 37*ggml_row_size(type, first));
        }
    }
    {
        // a rank tensor is an ordinary tensor: decoding it gives the slice of the decoded row
        cut_case c(GGML_TYPE_Q4_0, 128, 3, 1, 0, 64, 64);
        c.load();
        float whole[128], half[64];
        auto to_float = ggml_internal_get_type_traits(GGML_TYPE_Q4_0).to_float;
        const size_t row = ggml_row_size(GGML_TYPE_Q4_0, 128);
        for (int ir = 0; ir < 3; ++ir) {
            to_float(c.source.data() + ir*row, whole, 128);
            for (int r = 0; r < 2; ++r) {
                to_float((char *) c.part[r]->data + ir*c.part[r]->nb[1], half, 64);
                assert(!memcmp(half, whole + 64*r, sizeof(half)));
            }
        }
    }

    printf("illegal cuts\n");
    assert(cut_case(GGML_TYPE_Q4_0, 128, 4, 1, 0, 48, 80).rejected());   // inside a block
    assert(cut_case(GGML_TYPE_Q4_0, 128, 4, 1, 0, 64, 32).rejected());   // does not cover the row
    assert(cut_case(GGML_TYPE_F32, 16, 8, 1, 1, 3, 4).rejected());       // does not cover the rows
    assert(cut_case(GGML_TYPE_Q8_0_R8, 128, 16, 1, 1, 8, 8).rejected()); // interleaved rows

    printf("experts and fused weights\n");
    {
        cut_case up(GGML_TYPE_Q4_0, 64, 32, 5, 1, 16, 16), down(GGML_TYPE_Q4_0, 64, 16, 5, 0, 32, 32);
        up.load(); down.load();
        assert(up.round_trip() && down.round_trip());
        // last expert of rank 1: rows 16..31 of the source expert
        assert(!memcmp((char *) up.part[1]->data + 4*up.part[1]->nb[2], up.source.data() + 4*up.parent->nb[2] + 16*up.parent->nb[1], 16*up.parent->nb[1]));

        // gate and up fused: each rank gets a range of both
        const ranges_t fused = {{{0, 8}, {16, 8}}, {{8, 8}, {24, 8}}};
        cut_case c(GGML_TYPE_Q4_0, 64, 32, 5, 1, 16, 16, &fused);
        c.load();
        assert(c.round_trip());
        const size_t row = c.parent->nb[1];
        assert(!memcmp((char *) c.part[1]->data + 8*row, c.source.data() + 24*row, 8*row));
        const ranges_t overlap = {{{0, 16}}, {{8, 16}}};
        assert(cut_case(GGML_TYPE_Q4_0, 64, 32, 1, 1, 16, 16, &overlap).rejected());
    }
    {
        cut_case heads(GGML_TYPE_F32, 8, 4, 6, 2, 2, 4);
        heads.load();
        assert(heads.round_trip());
    }
}

// a rank tensor that was repacked cannot be joined again, but asking for it is harmless
// does fn end the process with SIGABRT? Runs in a child process, before the worker teams exist.
template <typename F> static bool aborts(F && fn) {
    fflush(stdout);
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        if (!freopen("/dev/null", "w", stderr)) _exit(1);
        prctl(PR_SET_DUMPABLE, 0); // no core file
        fn();
        _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

static void test_repacked_readback() {
    printf("reading repacked tensors\n");
    for (int dim : {-1, 0, 1}) {
        cut_case c(GGML_TYPE_Q8_0, 128, 16, 1, dim, dim == 0 ? 64 : 8, dim == 0 ? 64 : 8);
        c.load();
        assert(c.round_trip());
        for (int changed : {1, 3}) { // one rank, both ranks: the number of rows decides if a rank can be repacked
            for (int r = 0; r < 2; ++r) c.part[r]->type = changed >> r & 1 ? GGML_TYPE_Q8_0_R8 : GGML_TYPE_Q8_0;
            std::vector<char> dst(c.source.size(), 0x33);
            assert(!ggml_numa_tp_gather(c.parent, dst.data(), 0, dst.size()));
            assert(std::count(dst.begin(), dst.end(), 0x33) == (long) dst.size());
        }
    }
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
    ggml_backend_tensor_get(w, out.data(), 4*sizeof(float), 8*sizeof(float)); // a part of it
    assert(!memcmp(out.data(), in.data() + 4, 8*sizeof(float)));
    part[1]->type = GGML_TYPE_I32; // stands for a repacked rank tensor
    // neither an exception nor zeros: the process ends with a message. The calling code can ask before.
    assert(!ggml_numa_tp_can_gather(w));
    for (size_t size : {sizeof(float)*640, sizeof(float)*8}) assert(aborts([&] { ggml_backend_tensor_get(w, out.data(), 0, size); }));
    part[1]->type = GGML_TYPE_F32;
    assert(ggml_numa_tp_can_gather(w));
    ggml_backend_tensor_get(w, out.data(), 0, sizeof(float)*640);
    assert(in == out);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// allocations that cannot succeed leave nothing behind
static void test_out_of_memory() {
    printf("out of memory\n");
    for (int r = 0; r < 2; ++r) {
        auto buft = ggml_backend_numa_rank_buffer_type(r);
        assert(!ggml_backend_buft_alloc_buffer(buft, SIZE_MAX - 100));
        assert(!ggml_backend_buft_alloc_buffer(buft, (size_t) 1 << 50));
    }
    // weights[i]: a small part on rank 0 and `rows` rows of 4 TiB on rank 1; metadata only
    for (int64_t rows : {(int64_t) 1 << 8, (int64_t) 1 << 20}) { // 1 PiB; 2^62 bytes, four of them overflow
        ggml_context * ctx = ggml_init({ggml_tensor_overhead()*16, nullptr, true});
        ggml_tensor * weights[4], * parts[4][2];
        ggml_split_tensor_t splits[4];
        for (int i = 0; i < 4; ++i) {
            weights[i]  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
            parts[i][0] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
            parts[i][1] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) 1 << 40, rows);
            splits[i]   = {2, 1, weights[i], parts[i]};
            weights[i]->extra = &splits[i];
        }
        size_t size[2];
        assert(ggml_backend_numa_split_plan(ctx, size) == (rows == 1 << 8));
        assert(!ggml_backend_numa_split_alloc_ctx_tensors(ctx));
        for (int i = 0; i < 4; ++i) assert(!weights[i]->buffer && !parts[i][0]->buffer && !parts[i][0]->data && !parts[i][1]->data);
        ggml_free(ctx);
    }
}

static void test_teams(ggml_backend_t rank[2]) {
    printf("worker teams\n");
    ggml_context * ctx = ggml_init({ggml_tensor_overhead()*64 + ggml_graph_overhead()*2, nullptr, true});
    ggml_tensor * out[2];
    ggml_cgraph * graph[2];
    ggml_backend_buffer_t buf[2];
    for (int r = 0; r < 2; ++r) {
        ggml_context * c = ggml_init({ggml_tensor_overhead()*2, nullptr, true});
        ggml_tensor * a = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, 64);
        ggml_tensor * b = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, 32);
        buf[r] = ggml_backend_alloc_ctx_tensors_from_buft(c, ggml_backend_numa_rank_buffer_type(r));
        for (int i = 0; i < 256*64; ++i) ((float *) a->data)[i] = 1 + r;
        for (int i = 0; i < 256*32; ++i) ((float *) b->data)[i] = 0.5f;
        ggml_context * g = ggml_init({ggml_tensor_overhead()*2 + ggml_graph_overhead(), nullptr, true});
        out[r]   = ggml_mul_mat(g, a, b);
        graph[r] = ggml_new_graph(g);
        ggml_build_forward_expand(graph[r], out[r]);
        ggml_backend_buffer_t res = ggml_backend_alloc_ctx_tensors_from_buft(g, ggml_backend_numa_rank_buffer_type(r));
        assert(buf[r] && res);
    }
    for (int n_threads : {1, 3, 2}) {
        for (int r = 0; r < 2; ++r) ggml_backend_numa_rank_set_n_threads(rank[r], n_threads);
        std::atomic<int> inside{0};
        const bool ok = ggml_numa_tp_run(rank[0], rank[1], [&](int r) {
            // both teams have to be inside at the same time to get past this
            ++inside;
            while (inside < 2) std::this_thread::yield();
            for (int i = 0; i < 50; ++i) assert(ggml_backend_graph_compute(rank[r], graph[r]) == GGML_STATUS_SUCCESS);
        });
        assert(ok);
        for (int r = 0; r < 2; ++r) {
            for (int i = 0; i < 64*32; ++i) assert(((float *) out[r]->data)[i] == 128.f*(1 + r));
        }
    }
    // a rank that is told to stop does so without leaving its team in a bad state
    ggml_backend_numa_rank_set_abort_callback(rank[1], [](void *) { return true; }, nullptr);
    assert(ggml_backend_graph_compute(rank[1], graph[1]) == GGML_STATUS_ABORTED);
    ggml_backend_numa_rank_set_abort_callback(rank[1], nullptr, nullptr);
    assert(ggml_backend_graph_compute(rank[1], graph[1]) == GGML_STATUS_SUCCESS);
    ggml_free(ctx);
}

// A graph with an id is prepared once. The prepared form must follow the data pointers and the number of threads,
// and must not be used for another graph.
static void test_prepared_graphs(ggml_backend_t rank[2]) {
    printf("prepared graphs\n");
    ggml_context * ctx = ggml_init({(size_t) 4 << 20, nullptr, false});
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64), * b = ggml_dup_tensor(ctx, a);
    for (int i = 0; i < 64*64; ++i) { ((float *) a->data)[i] = 1; ((float *) b->data)[i] = 10; }
    auto graph_of = [&](ggml_tensor * out, uint64_t uid) {
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, ggml_fake_cpy(ctx, out, out)); // a node that is filtered out
        graph->uid = uid;
        return graph;
    };
    ggml_tensor * sum = ggml_add(ctx, a, a), * product = ggml_mul(ctx, b, ggml_add(ctx, b, b));
    ggml_cgraph * first = graph_of(sum, 1ull << 60), * second = graph_of(product, (1ull << 60) + 1);
    auto check = [&](ggml_cgraph * graph, ggml_tensor * out, float expected) {
        memset(out->data, 0, ggml_nbytes(out));
        assert(ggml_backend_graph_compute(rank[1], graph) == GGML_STATUS_SUCCESS);
        for (int i = 0; i < 64*64; ++i) assert(((float *) out->data)[i] == expected);
    };
    for (int n_threads : {2, 2, 5, 1, 2}) {
        ggml_backend_numa_rank_set_n_threads(rank[1], n_threads);
        check(first, sum, 2);
        check(second, product, 200);
    }
    std::swap(a->data, b->data); // like a buffer that has moved
    check(first, sum, 20);
    check(second, product, 2);
    for (uint64_t i = 0; i < 3000; ++i) { // more graphs than are kept
        first->uid = (1ull << 61) + i;
        assert(ggml_backend_graph_compute(rank[1], first) == GGML_STATUS_SUCCESS);
    }
    check(second, product, 2);
    ggml_free(ctx);
}

// copies outside of a graph: many ranges, odd sizes, one rank with nothing to do
static void test_copy(ggml_backend_t rank[2]) {
    printf("copies on the teams\n");
    for (int n_threads : {1, 3, 6}) {
        for (int r = 0; r < 2; ++r) ggml_backend_numa_rank_set_n_threads(rank[r], n_threads);
        for (size_t scale : {(size_t) 1, (size_t) 100000}) {
            for (int first : {0, 1}) {
                std::vector<char> src(17*scale + 40), dst(src.size(), 0x11), expected = dst;
                for (size_t i = 0; i < src.size(); ++i) src[i] = (char) (i*31 + i/255);
                std::vector<ggml_host_copy_range> copies[2];
                size_t at = 3;
                for (int i = 0; at + (i % 4 + 1)*scale + 1 < src.size(); ++i) {
                    const size_t n = (i % 4 + 1)*scale;
                    copies[first ? 1 : i % 2].push_back({dst.data() + at, src.data() + at, n});
                    memcpy(expected.data() + at, src.data() + at, n);
                    at += n + 1;
                }
                assert(ggml_numa_tp_copy(rank[0], rank[1], copies));
                assert(dst == expected);
            }
        }
    }
}

static std::set<std::string> thread_ids() {
    std::set<std::string> ids;
    for (const auto & entry : std::filesystem::directory_iterator("/proc/self/task")) ids.insert(entry.path().filename());
    return ids;
}

// a graph with less work than threads must not end pinned workers: new ones would all start on one CPU
static void test_team_size(ggml_backend_t rank[2]) {
    printf("team size\n");
    for (int r = 0; r < 2; ++r) ggml_backend_numa_rank_set_n_threads(rank[r], 6);
    auto run = [&](int rows) {
        ggml_context * ctx = ggml_init({(size_t) 1 << 20, nullptr, false});
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, rows);
        memset(a->data, 0, ggml_nbytes(a));
        ggml_tensor * out = ggml_soft_max(ctx, a); // uses at most one thread per row
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        for (int r = 0; r < 2; ++r) assert(ggml_backend_graph_compute(rank[r], graph) == GGML_STATUS_SUCCESS);
        for (int i = 0; i < 64*rows; ++i) assert(((float *) out->data)[i] == 1.f/64);
        ggml_free(ctx);
    };
    run(64);
    const auto before = thread_ids();
    for (int rows : {3, 64, 1, 2, 64}) run(rows);
    assert(thread_ids() == before);
}

// worker 0 of rank 0 is the thread that evaluates the graph, see GGML_NUMA_TP_CALLER
static bool caller_is_worker() {
    const char * e = getenv("GGML_NUMA_TP_CALLER");
    return !e || atoi(e) != 0;
}

static cpu_set_t own_affinity() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    assert(sched_getaffinity(0, sizeof(mask), &mask) == 0);
    return mask;
}
static cpu_set_t g_affinity; // of the main thread at the start

// Threads of this process pinned to each CPU of a rank, in the order of the rank's list. The main thread is only
// pinned during an evaluation; any other thread that can run on several CPUs is an error.
static std::vector<int> pinned_threads(int rank) {
    int n_cpus = 0;
    const int32_t * cpus = ggml_numa_rank_cpus(rank, &n_cpus);
    std::vector<int> count(n_cpus, 0);
    for (const auto & id : thread_ids()) {
        const pid_t tid = std::stoi(id);
        cpu_set_t mask;
        CPU_ZERO(&mask);
        if (tid == getpid() || sched_getaffinity(tid, sizeof(mask), &mask) != 0) continue; // the thread has just ended
        assert(CPU_COUNT(&mask) == 1);
        for (int i = 0; i < n_cpus; ++i) count[i] += CPU_ISSET(cpus[i], &mask) != 0;
    }
    return count;
}

// a refused CPU is tried again, less and less often, and success is remembered
static void test_pin_worker() {
    printf("refused affinity\n");
    cpu_set_t mask;
    CPU_ZERO(&mask);
    assert(sched_getaffinity(0, sizeof(mask), &mask) == 0);
    int cpu = 0;
    while (!CPU_ISSET(cpu, &mask)) ++cpu;
    std::thread([cpu] {
        auto calls = [cpu](int n, bool expected) {
            const int before = g_affinity_calls;
            for (int i = 0; i < n; ++i) assert(ggml_numa_pin_worker(cpu) == expected);
            return g_affinity_calls - before;
        };
        g_affinity_refused = true;
        assert(calls(1, false) == 1);
        const int n = calls(100000, false);
        assert(n > 10 && n < 50);
        g_affinity_refused = false;
        bool ok = false;
        for (int i = 0; i < 5000 && !ok; ++i) ok = ggml_numa_pin_worker(cpu);
        assert(ok && calls(1000, true) == 0);
        assert(!ggml_numa_pin_worker(-1) && !ggml_numa_pin_worker(1 << 20)); // no such CPU
        assert(calls(1, true) == 0);
    }).join();
}

// every rank runs n_threads workers on n_threads different CPUs
static void check_distribution(int n_threads, const char * when) {
    for (int r = 0; r < 2; ++r) {
        std::vector<int> count;
        bool ok = false;
        for (int wait = 0; wait < 200 && !ok; ++wait) { // OpenMP ends surplus threads in the background
            if (wait) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            count = pinned_threads(r);
            ok = true;
            for (int i = 0; i < (int) count.size(); ++i) ok = ok && count[i] == (i < n_threads && !(caller_is_worker() && r == 0 && i == 0));
        }
        if (ok) continue;
        printf("%s: rank %d, threads per CPU:", when, r);
        for (int c : count) printf(" %d", c);
        printf(", expected %d CPUs with one\n", n_threads);
        assert(false);
    }
}

// Workers end and new ones start: 12 -> 3 -> 12 threads, and a foreign parallel region on the coordinators.
static void test_worker_cpus(ggml_backend_t rank[2]) {
    int n_cpus[2];
    for (int r = 0; r < 2; ++r) ggml_numa_rank_cpus(r, &n_cpus[r]);
    const int many = std::min({12, n_cpus[0], n_cpus[1]});
    if (many < 4) {
        printf("worker CPUs: skipped, needs 4 CPUs on each node\n");
        return;
    }
    printf("worker CPUs, %d threads per rank\n", many);
    ggml_context * ctx = ggml_init({(size_t) 1 << 20, nullptr, false});
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 256);
    memset(a->data, 0, ggml_nbytes(a));
    ggml_tensor * out = ggml_soft_max(ctx, a);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto run = [&](int n_threads) {
        for (int r = 0; r < 2; ++r) {
            ggml_backend_numa_rank_set_n_threads(rank[r], n_threads);
            assert(ggml_backend_graph_compute(rank[r], graph) == GGML_STATUS_SUCCESS);
        }
    };
    for (int round = 0; round < 5; ++round) {
        run(many); check_distribution(many, "many");
        run(3);    check_distribution(3,    "few");
    }
    run(1); // no parallel region, the workers stay
    run(many); check_distribution(many, "many after one");
#ifdef _OPENMP
    // not started by the team, so its size does not tell that the workers have changed
    for (int round = 0; round < 5; ++round) {
        const bool ok = ggml_numa_tp_run(rank[0], rank[1], [&](int r) {
            #pragma omp parallel num_threads(2)
            { volatile int x = 0; (void) x; }
            assert(ggml_backend_graph_compute(rank[r], graph) == GGML_STATUS_SUCCESS);
        });
        assert(ok);
        check_distribution(many, "after another parallel region");
    }
#endif
    ggml_free(ctx);
}

static void test_reduce(ggml_backend_t rank[2]) {
    printf("sum of the partial results\n");
    for (int r = 0; r < 2; ++r) ggml_backend_numa_rank_set_n_threads(rank[r], 2);
    for (int64_t n : {1, 15, 16, 17, 2048, 33*2048, 512*2048}) {
        ggml_context * ctx = ggml_init({ggml_tensor_overhead()*4, nullptr, true});
        ggml_tensor * p[2] = { ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n) };
        std::vector<float> a(n), b(n), sum(n);
        for (int64_t i = 0; i < n; ++i) { a[i] = 0.1f*(i % 97); b[i] = -0.3f*(i % 89); sum[i] = a[i] + b[i]; }
        ggml_backend_buffer_t buf[2];
        for (int r = 0; r < 2; ++r) {
            buf[r] = ggml_backend_buft_alloc_buffer(ggml_backend_numa_rank_buffer_type(r), ggml_nbytes(p[r]));
            p[r]->buffer = buf[r];
            p[r]->data   = ggml_backend_buffer_get_base(buf[r]);
        }
        ggml_tensor * red = ggml_reduce(ctx, p, 2, GGML_OP_ADD);
        assert(ggml_numa_tp_is_reduce(red));
        for (int late = 0; late < 3; ++late) { // rank 0 late, rank 1 late, none
            ggml_numa_tp_run(rank[0], rank[1], [&](int r) {
                if (r == late) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                memcpy(p[r]->data, r == 0 ? a.data() : b.data(), n*sizeof(float));
                ggml_numa_tp_sync(r);
                ggml_numa_tp_reduce(r, red);
                ggml_numa_tp_sync(r);
                // each rank sees the complete sum in its own memory
                assert(!memcmp(p[r]->data, sum.data(), n*sizeof(float)));
            });
        }
        for (int r = 0; r < 2; ++r) ggml_backend_buffer_free(buf[r]);
        ggml_free(ctx);
    }
}

// Workers that go through a list of steps together, like the splits of a graph. Rank `bad` fails at step `at`: it reports
// it, or its worker 0 throws. All workers of both ranks have to notice it at the same step.
enum failure { NONE, REPORT, THROW };
static void test_walk(ggml_backend_t rank[2]) {
    printf("workers of a shared region\n");
    const int n_steps = 40;
    std::vector<char> from(3 << 20), to(from.size());
    for (size_t i = 0; i < from.size(); ++i) from[i] = (char) (i*7 + i/251);
    for (auto n_threads : std::vector<std::pair<int, int>>{{1, 1}, {2, 2}, {2, 1}, {3, 2}, {5, 4}, {12, 12}}) {
        ggml_backend_numa_rank_set_n_threads(rank[0], n_threads.first);
        ggml_backend_numa_rank_set_n_threads(rank[1], n_threads.second);
        for (failure kind : {NONE, REPORT, THROW, NONE}) for (int bad = 0; bad < 2; ++bad) for (int at : {0, 1, n_steps - 1}) {
            std::atomic<int> serial[2] = {{0}, {0}}, alone[2] = {{0}, {0}}; // steps that worker 0 has done, with and without `leader`
            std::vector<int> failed_at[2], left_at[2], cpu[2];
            for (int r = 0; r < 2; ++r) {
                const int n = r ? n_threads.second : n_threads.first;
                failed_at[r].assign(n, -1); left_at[r].assign(n, -1); cpu[r].assign(n, -1);
            }
            const bool ok = ggml_numa_tp_run(rank[0], rank[1], [&](int r) {
                const bool shared = ggml_numa_tp_shares_team();
                ggml_numa_tp_walk(shared, [&](ggml_numa_tp_worker & w) {
                    assert(w.rank == r && w.nth == (shared ? (int) cpu[r].size() : 1));
                    const cpu_set_t mask = own_affinity();
                    for (int c = 0; c < CPU_SETSIZE && CPU_COUNT(&mask) == 1; ++c) if (CPU_ISSET(c, &mask)) cpu[r][w.ith] = c;
                    for (int i = 0; i < n_steps; ++i) {
                        if (!w.sync()) { left_at[r][w.ith] = i; return; }
                        if (!w.ok && failed_at[r][w.ith] < 0) failed_at[r][w.ith] = i;
                        const bool stay = w.leader([&] {
                            if (kind == THROW && r == bad && i == at) throw std::runtime_error("test");
                            serial[r].fetch_add(1, std::memory_order_relaxed);
                            if (i != 5) return;
                            // a large block, with the help of the others
                            ggml_tensor dst = {}, src = {};
                            dst.type = src.type = GGML_TYPE_I8;
                            dst.ne[0] = src.ne[0] = (int64_t) from.size()/2;
                            for (int d = 1; d < GGML_MAX_DIMS; ++d) dst.ne[d] = src.ne[d] = 1;
                            for (int d = 0; d < GGML_MAX_DIMS; ++d) dst.nb[d] = src.nb[d] = d ? from.size()/2 : 1;
                            static ggml_backend_buffer_t buffer[2] = { ggml_backend_buft_alloc_buffer(ggml_backend_numa_rank_buffer_type(0), 64),
                                                                       ggml_backend_buft_alloc_buffer(ggml_backend_numa_rank_buffer_type(1), 64) };
                            dst.buffer = src.buffer = buffer[r];
                            dst.data = to.data() + r*(from.size()/2);
                            src.data = from.data() + r*(from.size()/2);
                            ggml_backend_tensor_copy(&src, &dst);
                        });
                        if (!stay) { left_at[r][w.ith] = i; return; }
                        if (w.ith == 0) {
                            if (i == 7) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            alone[r].fetch_add(1, std::memory_order_relaxed);
                        }
                        if (!w.sync()) { left_at[r][w.ith] = i; return; }
                        // both ranks have finished the step, worker 0 may be further already
                        for (auto * done : {serial, alone}) for (int k = 0; k < 2; ++k) assert(done[k].load(std::memory_order_relaxed) > i);
                        if (kind == REPORT && r == bad && i == at) w.ok = false;
                    }
                });
            });
            assert(ok == (kind != THROW));
            for (int r = 0; r < 2; ++r) {
                const bool shared = cpu[r].size() > 1 && cpu[r][1] >= 0;
                int n_cpus = 0;
                const int32_t * cpus = ggml_numa_rank_cpus(r, &n_cpus);
                for (int i = 0; i < (shared ? (int) cpu[r].size() : 1); ++i) {
                    assert(cpu[r][i] == cpus[i % n_cpus]);
                    if (shared || r != bad) assert(left_at[r][i] == (kind == THROW ? at : -1)); // else thrown right through
                    assert(failed_at[r][i] == (kind == REPORT && at + 1 < n_steps && r != bad ? at + 1 : failed_at[r][0]));
                    if (kind == NONE) assert(failed_at[r][i] == -1);
                }
            }
            if (kind == NONE) assert(from == to);
            std::fill(to.begin(), to.end(), 0);
            const cpu_set_t now = own_affinity();
            assert(CPU_EQUAL(&now, &g_affinity)); // the caller gets its CPUs back
        }
    }
}

// a rank that leaves with an exception neither blocks the other one nor breaks the next run
static void test_failures(ggml_backend_t rank[2]) {
    printf("failures\n");
    for (int bad = 0; bad < 2; ++bad) {
        for (int n_before : {0, 1, 3}) {
            int passed[2] = {0, 0};
            const bool ok = ggml_numa_tp_run(rank[0], rank[1], [&](int r) {
                for (int i = 0; i < 5; ++i) {
                    if (r == bad && i == n_before) throw std::runtime_error("test");
                    if (!ggml_numa_tp_sync(r)) return;
                    ++passed[r];
                }
            });
            assert(!ok && passed[0] == n_before && passed[1] == n_before);
            int count[2] = {0, 0};
            assert(ggml_numa_tp_run(rank[0], rank[1], [&](int r) {
                for (int i = 0; i < 100; ++i) count[r] += ggml_numa_tp_sync(r);
            }));
            assert(count[0] == 100 && count[1] == 100);
        }
    }
    assert(!ggml_numa_tp_run(rank[0], rank[1], [](int) { throw std::runtime_error("test, both ranks"); }));
    assert(ggml_numa_tp_run(rank[0], rank[1], [](int) {}));
}

// ---- the inputs of a split are copied before the split of the other rank in front of it, if they do not need it

// A graph for both ranks. The same operations without ranks give the reference.
struct rank_graph {
    ggml_context * ctx = ggml_init({ggml_tensor_overhead()*1024 + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_backend_sched_t sched;     // NULL: reference
    ggml_backend_t * rank;
    std::vector<ggml_tensor *> inputs;

    rank_graph(ggml_backend_sched_t sched, ggml_backend_t * rank) : sched(sched), rank(rank) {}
    ~rank_graph() { ggml_free(ctx); }
    ggml_tensor * input(int64_t n) {
        inputs.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n));
        ggml_set_input(inputs.back());
        return inputs.back();
    }
    ggml_tensor * on(int r, ggml_tensor * t) {
        if (sched) ggml_backend_sched_set_tensor_backend(sched, t, rank[r]);
        ggml_build_forward_expand(graph, t);
        return t;
    }
    void fill_inputs() {
        for (size_t k = 0; k < inputs.size(); ++k) {
            if (!inputs[k]->buffer) continue; // not used by the graph
            std::vector<float> data(inputs[k]->ne[0]);
            for (size_t i = 0; i < data.size(); ++i) data[i] = 0.25f + 0.01f*((i*7 + k*13) % 101);
            ggml_backend_tensor_set(inputs[k], data.data(), 0, ggml_nbytes(inputs[k]));
        }
    }
};
static std::vector<float> values(const ggml_tensor * t) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}
using build_t = std::function<ggml_tensor *(rank_graph &)>;

// Computes the graph twice on the ranks and once without them. Returns the number of splits with early inputs.
static int check_graph(ggml_backend_t rank[2], const build_t & build) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    std::vector<float> expected;
    {
        rank_graph g(nullptr, rank);
        ggml_tensor * out = build(g);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g.ctx, cpu);
        g.fill_inputs();
        assert(ggml_backend_graph_compute(cpu, g.graph) == GGML_STATUS_SUCCESS);
        expected = values(out);
        ggml_backend_buffer_free(buf);
    }
    ggml_backend_t backends[3] = { rank[0], rank[1], cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 3, 1024, false);
    int n_early;
    {
        rank_graph g(sched, rank);
        ggml_tensor * out = build(g);
        ggml_set_output(out);
        assert(ggml_backend_sched_alloc_graph(sched, g.graph));
        n_early = ggml_backend_sched_n_early_inputs(sched);
        for (int run = 0; run < 2; ++run) {
            g.fill_inputs();
            assert(ggml_backend_sched_graph_compute(sched, g.graph) == GGML_STATUS_SUCCESS);
            assert(values(out) == expected);
        }
    }
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    return n_early;
}

// A rank arrives and leaves at once: the workers of the other one must all have seen it, or none.
static void test_leaving_at_once(ggml_backend_t rank[2]) {
    for (int r = 0; r < 2; ++r) ggml_backend_numa_rank_set_n_threads(rank[r], 3);
    for (int i = 0; i < 3000; ++i) {
        const int bad = i % 2;
        assert(!ggml_numa_tp_run(rank[0], rank[1], [&](int r) {
            ggml_numa_tp_walk(ggml_numa_tp_shares_team(), [&](ggml_numa_tp_worker & w) {
                if (!w.sync()) return;
#ifdef _OPENMP
                #pragma omp barrier
#endif
                if (r == bad && !w.leader([&] { throw 0; })) return;
                w.sync();
            });
        }));
    }
}

// Every caller has its own OpenMP workers, and evaluations from several threads take turns.
static void test_callers() {
    printf("evaluations from several threads\n");
    auto evaluate = [&](int n_threads, int n_rounds) {
        ggml_backend_t own[2] = { ggml_backend_numa_rank_init(0), ggml_backend_numa_rank_init(1) };
        assert(own[0] && own[1]);
        for (int r = 0; r < 2; ++r) ggml_backend_numa_rank_set_n_threads(own[r], n_threads);
        for (int i = 0; i < n_rounds; ++i) {
            check_graph(own, [&](rank_graph & g) {
                ggml_tensor * x = g.input(5000), * y = g.input(5000);
                ggml_tensor * a = g.on(0, ggml_add(g.ctx, x, y)), * b = g.on(1, ggml_mul(g.ctx, x, y));
                for (int k = 0; k < 6; ++k) {
                    ggml_tensor * c = g.on(0, ggml_add(g.ctx, a, b));
                    b = g.on(1, ggml_scale(g.ctx, ggml_mul(g.ctx, a, b), 0.5f));
                    a = c;
                }
                return g.on(0, ggml_add(g.ctx, a, b));
            });
        }
        for (auto backend : own) ggml_backend_free(backend);
        const cpu_set_t now = own_affinity();
        assert(CPU_EQUAL(&now, &g_affinity));
    };
    for (int i = 0; i < 4; ++i) std::thread(evaluate, 1 + i, 3).join(); // one after the other
    std::vector<std::thread> callers;                                  // at the same time, with different team sizes
    for (int i = 0; i < 3; ++i) callers.emplace_back(evaluate, 1 + i, 20);
    for (auto & t : callers) t.join();
    evaluate(3, 3);
}

static void test_early_inputs(ggml_backend_t rank[2]) {
    printf("inputs copied early\n");
    const int64_t n = 4096;
    for (int r = 0; r < 2; ++r) ggml_backend_numa_rank_set_n_threads(rank[r], 2);

    // rank 1, rank 0, rank 1: the last two need the same new input, none needs a result of the other rank
    auto shared_input = [&](int reads) {
        return [n, reads](rank_graph & g) {
            ggml_tensor * x = g.input(n), * y = g.input(n);
            ggml_tensor * b = g.on(1, ggml_sqr(g.ctx, x));
            ggml_tensor * a = g.on(0, ggml_sqr(g.ctx, y));
            a = g.on(0, ggml_add(g.ctx, a, y));
            switch (reads) {
                case 0: b = g.on(1, ggml_mul(g.ctx, b, y)); break;                                       // the input
                case 1: b = g.on(1, ggml_mul(g.ctx, b, a)); break;                                       // a result of rank 0
                case 2: b = g.on(1, ggml_mul(g.ctx, b, ggml_view_1d(g.ctx, a, n, 0))); break;            // a view of it
                case 3: a = g.on(0, ggml_scale_inplace(g.ctx, a, 0.5f)); b = g.on(1, ggml_mul(g.ctx, b, a)); break; // changed in place
            }
            return g.on(0, ggml_add(g.ctx, a, b));
        };
    };
    const int n_shared = check_graph(rank, shared_input(0));
    // the splits of y on both ranks: one and two splits early. Reading `a` has to wait for rank 0.
    assert(n_shared == 2);
    for (int reads = 1; reads < 4; ++reads) assert(check_graph(rank, shared_input(reads)) < n_shared);

    // Random graphs. The allocator reuses the memory of everything that is not needed any more, also for the copies.
    int n_early = 0;
    for (unsigned seed = 1; seed <= 300; ++seed) {
        n_early += check_graph(rank, [&](rank_graph & g) {
            unsigned state = seed*2654435761u;
            auto next = [&](unsigned m) { state = state*1664525u + 1013904223u; return (state >> 16) % m; };
            std::vector<std::pair<ggml_tensor *, int>> live; // value, and the rank it is on. -1: input
            for (unsigned k = 0; k < 2 + seed % 3; ++k) live.push_back({g.input(n), -1});
            int r = 0;
            for (int i = 0; i < 40; ++i) {
                if (next(3) == 0) r = 1 - r;
                // mostly inputs and values of the same rank, so that splits without a dependence exist
                auto pick = [&] {
                    size_t k = next(live.size());
                    for (int tries = 0; tries < 6 && live[k].second == 1 - r; ++tries) k = next(live.size());
                    return live[k];
                };
                const auto a = pick(), b = pick();
                ggml_tensor * t;
                switch (next(5)) {
                    case 0:  t = ggml_mul(g.ctx, a.first, b.first); t = ggml_scale(g.ctx, g.on(r, t), 0.7f); break;
                    case 1:  t = ggml_add(g.ctx, ggml_view_1d(g.ctx, a.first, n, 0), b.first); break;
                    case 2:  t = ggml_tanh(g.ctx, a.first); break;
                    default: t = ggml_add(g.ctx, a.first, b.first); t = ggml_scale(g.ctx, g.on(r, t), 0.5f); break;
                }
                live.push_back({g.on(r, t), r});
                if (live.size() > 7) live.erase(live.begin() + next(5));
            }
            ggml_tensor * sum = nullptr;
            for (auto & v : live) sum = sum ? g.on(1, ggml_add(g.ctx, sum, v.first)) : g.on(1, ggml_scale(g.ctx, v.first, 1.0f));
            return sum;
        });
    }
    printf("  random graphs: %d splits with early inputs\n", n_early);
    assert(n_early > 100);

    // cancelled at every point: both ranks come back, and the next evaluation is right
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t backends[3] = { rank[0], rank[1], cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 3, 1024, false);
    {
        rank_graph g(sched, rank);
        ggml_tensor * out = shared_input(0)(g);
        ggml_set_output(out);
        assert(ggml_backend_sched_alloc_graph(sched, g.graph) && ggml_backend_sched_n_early_inputs(sched) == 2);
        g.fill_inputs();
        assert(ggml_backend_sched_graph_compute(sched, g.graph) == GGML_STATUS_SUCCESS);
        const auto expected = values(out);
        std::atomic<int> left{0};
        auto cancel = [](void * data) { return ((std::atomic<int> *) data)->fetch_sub(1) == 0; };
        for (int n_threads : {1, 2, 3, 5}) for (int at = 0; at < 6; ++at) {
            for (int r = 0; r < 2; ++r) ggml_backend_numa_rank_set_n_threads(rank[r], n_threads - (n_threads > 2 ? r : 0));
            left = at;
            for (int r = 0; r < 2; ++r) ggml_backend_numa_rank_set_abort_callback(rank[r], cancel, &left);
            g.fill_inputs();
            const auto status = ggml_backend_sched_graph_compute(sched, g.graph);
            for (int r = 0; r < 2; ++r) ggml_backend_numa_rank_set_abort_callback(rank[r], nullptr, nullptr);
            assert(status == (left < 0 ? GGML_STATUS_ABORTED : GGML_STATUS_SUCCESS));
            g.fill_inputs();
            assert(ggml_backend_sched_graph_compute(sched, g.graph) == GGML_STATUS_SUCCESS && values(out) == expected);
        }
    }
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
}

// A rank with one KV head: a few tokens at once must give the same as one after the other.
static void test_attention(ggml_backend_t rank[2]) {
    printf("attention of a few tokens\n");
    const int64_t dk = 64, n_head = 8;
    for (int threads : {1, 2, 5, 12}) for (int64_t n_kv : {64, 352, 1600}) for (int64_t n_tok : {2, 4, 7}) {
        ggml_backend_numa_rank_set_n_threads(rank[0], threads);
        ggml_context * ctx = ggml_init({ggml_tensor_overhead()*64 + 2*ggml_graph_overhead(), nullptr, true});
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dk, n_tok, n_head);
        ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dk, n_kv, 1);
        ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dk, n_kv, 1);
        ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_tok + GGML_KQ_MASK_PAD);
        const float scale = 1.0f/sqrtf(dk);
        ggml_tensor * all = ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0.0f, 0.0f);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, all);
        std::vector<ggml_tensor *> single;
        for (int64_t i = 0; i < n_tok; ++i) {
            ggml_tensor * qi = ggml_view_3d(ctx, q, dk, 1, n_head, q->nb[1], q->nb[2], i*q->nb[1]);
            ggml_tensor * mi = ggml_view_2d(ctx, m, n_kv, GGML_KQ_MASK_PAD, m->nb[1], i*m->nb[1]);
            single.push_back(ggml_flash_attn_ext(ctx, qi, k, v, mi, scale, 0.0f, 0.0f));
            ggml_build_forward_expand(graph, single.back());
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_numa_rank_buffer_type(0));
        auto value = [](int64_t i) { return 0.01f*((i*7919 + 13) % 199) - 1.0f; };
        for (int64_t i = 0; i < ggml_nelements(q); ++i) ((float *) q->data)[i] = 2*value(i);
        for (int64_t i = 0; i < ggml_nelements(k); ++i) ((ggml_fp16_t *) k->data)[i] = ggml_fp32_to_fp16(value(i*3 + 1));
        for (int64_t i = 0; i < ggml_nelements(v); ++i) ((ggml_fp16_t *) v->data)[i] = ggml_fp32_to_fp16(value(i*5 + 2));
        for (int64_t i = 0; i < m->ne[1]; ++i) for (int64_t j = 0; j < n_kv; ++j) { // each token sees one cell more
            ((ggml_fp16_t *) m->data)[i*n_kv + j] = ggml_fp32_to_fp16(j < n_kv - 28 + std::min(i, n_tok) ? 0.0f : -INFINITY);
        }
        assert(ggml_backend_graph_compute(rank[0], graph) == GGML_STATUS_SUCCESS);
        const float * a = (const float *) all->data; // dk, heads, tokens
        for (int64_t i = 0; i < n_tok; ++i) {
            const float * b = (const float *) single[i]->data;
            for (int64_t j = 0; j < dk*n_head; ++j) assert(std::fabs(a[i*dk*n_head + j] - b[j]) < 2e-4f);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

// graphs that must be refused before the ranks start
static void test_validate() {
    printf("validation\n");
    ggml_context * ctx = ggml_init({ggml_tensor_overhead()*32 + 3*ggml_graph_overhead(), nullptr, true});
    ggml_backend_buffer_t buf[2];
    for (int r = 0; r < 2; ++r) buf[r] = ggml_backend_buft_alloc_buffer(ggml_backend_numa_rank_buffer_type(r), 4096);
    auto place = [&](ggml_tensor * t, int rank, size_t offset) {
        t->buffer = buf[rank];
        t->data   = (char *) ggml_backend_buffer_get_base(buf[rank]) + offset;
        return t;
    };
    ggml_tensor * x[2], * part[2];
    for (int r = 0; r < 2; ++r) {
        x[r]    = place(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64), r, 0);
        part[r] = place(ggml_sqr(ctx, x[r]), r, 1024);
    }
    ggml_tensor * sum = ggml_reduce(ctx, part, 2, GGML_OP_ADD);
    sum->buffer = part[1]->buffer;
    sum->data   = part[1]->data;
    ggml_tensor * other = place(ggml_sqr(ctx, x[0]), 0, 2048); // unrelated work of rank 0 before the sum

    ggml_cgraph * graph[3];
    for (auto & g : graph) g = ggml_new_graph(ctx);
    auto set = [](ggml_cgraph * g, std::vector<ggml_tensor *> nodes) {
        std::copy(nodes.begin(), nodes.end(), g->nodes);
        g->n_nodes = (int) nodes.size();
    };
    set(graph[0], {part[0], other});
    set(graph[1], {part[1]});
    set(graph[2], {sum});
    ggml_numa_tp_segment segments[3] = {{graph[0], 0}, {graph[1], 1}, {graph[2], 1}};
    auto ok = [&](bool allocated = true) { return ggml_numa_tp_validate(segments, 3, allocated); };
    assert(ok() && ok(false));

    part[0]->type = GGML_TYPE_F16;       assert(!ok() && !ok(false)); part[0]->type = GGML_TYPE_F32;
    part[0]->ne[0] = 32;                 assert(!ok(false));          part[0]->ne[0] = 64;
    part[0]->nb[0] = 8;                  assert(!ok(false));          part[0]->nb[0] = 4;
    sum->src[0] = nullptr;               assert(!ok(false));          sum->src[0] = part[0];
    sum->op_params[2] = 1;               assert(!ok(false));          sum->op_params[2] = 2;
    place(part[0], 1, 1024);             assert(!ok());               // memory of the other rank
    place(part[0], 0, 4096 - 64);        assert(!ok());               // past the end of the buffer
    place(part[0], 0, 1024);             assert(ok());
    place(other, 0, 1024 + 128);         assert(!ok());               // written over the partial result
    place(other, 0, 2048);               assert(ok());
    set(graph[0], {other});              assert(!ok());               // never computed
    set(graph[0], {part[0], other});
    set(graph[2], {other, sum});         assert(!ok(false));          // not the first node

    // dst holds src only because both are operands of the sum
    ggml_tensor * alias = ggml_fake_cpy(ctx, part[0], part[1]);
    alias->buffer = part[0]->buffer; alias->data = part[0]->data;
    set(graph[2], {sum, alias});         assert(ok());
    alias->src[1] = x[1];                assert(!ok());
    alias->src[1] = part[1];

    // the memory of an operand is used again between the sum and the copy
    ggml_tensor * after = place(ggml_sqr(ctx, x[0]), 0, 1024 + 128);
    set(graph[2], {sum, after, alias});  assert(!ok());
    place(after, 0, 2048);               assert(ok());
    ggml_tensor * after1 = place(ggml_sqr(ctx, x[1]), 1, 1024);
    set(graph[2], {sum, after1, alias}); assert(!ok());
    set(graph[2], {sum, alias, after1}); assert(ok());

    // later nodes see the sum through a partial result, a view of it or the sum itself, not through its older names
    ggml_tensor * older = place(ggml_sqr(ctx, x[0]), 0, 1024);
    ggml_tensor * view = ggml_view_1d(ctx, part[0], 32, 64);
    view->buffer = buf[0]; view->data = (char *) part[0]->data + 64;
    for (auto [source, allowed] : { std::pair<ggml_tensor *, bool>{part[0], true}, {view, true}, {sum, true}, {older, false} }) {
        ggml_tensor * reader = place(ggml_sqr(ctx, source), 0, 3072);
        set(graph[2], {sum, reader});    assert(ok() == allowed);
        // once other data is there, its name is right again
        set(graph[2], {sum, older, reader}); assert(ok());
    }

    // copies of split inputs are written before the sum
    ggml_tensor * copy = place(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64), 0, 2048);
    segments[2].inputs = {copy};
    set(graph[2], {sum, alias});         assert(ok());
    place(copy, 0, 1024 + 128);          assert(!ok());
    segments[0].inputs = {copy};
    segments[2].inputs = {};             assert(ok()); // before the partial result is computed
    for (int r = 0; r < 2; ++r) ggml_backend_buffer_free(buf[r]);
    ggml_free(ctx);
}

static void test_routing_check() {
    ggml_numa_tp_stats stats;
    printf("routing check\n");
    ggml_context * ctx = ggml_init({(size_t) 1 << 20, nullptr, false});
    ggml_tensor * ids[2], * coefficients[2];
    ggml_cgraph * graph[2];
    for (int r = 0; r < 2; ++r) {
        ggml_tensor * all = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 3); // like top-k: a view of the first columns
        ids[r]          = ggml_view_2d(ctx, all, 2, 3, all->nb[1], 0);
        coefficients[r] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 2, 3);
        for (int i = 0; i < 24; ++i) ((int32_t *) all->data)[i] = i % 8 < 2 ? i : 100*r + i; // unselected ones may differ
        for (int i = 0; i < 6; ++i) ((float *) coefficients[r]->data)[i] = 0.1f*i;
        ggml_numa_tp_mark_routing(ids[r], coefficients[r], 7);
        assert((ids[r]->flags & GGML_TENSOR_FLAG_OUTPUT) && (all->flags & GGML_TENSOR_FLAG_OUTPUT));
        graph[r] = ggml_new_graph_custom(ctx, 8, false);
        graph[r]->nodes[0] = ids[r];
        graph[r]->nodes[1] = coefficients[r];
        graph[r]->n_nodes  = 2;
    }
    const ggml_numa_tp_segment segments[2] = {{graph[0], 0}, {graph[1], 1}};
    assert(ggml_numa_tp_check_routing(segments, 2, stats) == 0);
    ((int32_t *) ids[1]->data)[8 + 1] ^= 1;     // another expert for token 1
    assert(ggml_numa_tp_check_routing(segments, 2, stats) == 1);
    ((float *) coefficients[1]->data)[5] += 1e-7f;
    assert(ggml_numa_tp_check_routing(segments, 2, stats) == 2);
    assert(stats.routing_checked == 6 && stats.routing_missing == 0);
    assert(ggml_numa_tp_check_routing(segments, 1, stats) == 2 && stats.routing_missing == 2); // the other rank is missing
    stats.routing_expected = 2;
    assert(ggml_numa_tp_check_routing(segments, 2, stats) == 2 && stats.routing_missing == 2);
    stats.routing_expected = 4;
    assert(ggml_numa_tp_check_routing(segments, 2, stats) == 4); // both ranks lack a layer
    graph[0]->nodes[1]->name[0] = 'x';
    stats.routing_expected = -1;
    assert(ggml_numa_tp_check_routing(segments, 2, stats) == 2); // experts differ, coefficients on one rank only
    ggml_free(ctx);
}

int main() {
    g_affinity = own_affinity();
    ggml_free(ggml_init({0, nullptr, false}));
    test_cuts();
    test_routing_check();
    test_repacked_readback();

    ggml_numa_init(GGML_NUMA_STRATEGY_TP);
    if (!ggml_numa_tp_active()) {
        printf("test-numa-tp: rank tests skipped, they need two NUMA nodes\n");
        return 77;
    }
    test_rank_memory();
    test_out_of_memory();
    ggml_backend_t rank[2] = { ggml_backend_numa_rank_init(0), ggml_backend_numa_rank_init(1) };
    assert(rank[0] && rank[1] && ggml_backend_numa_rank(rank[1]) == 1);
    test_teams(rank);
    test_copy(rank);
    test_prepared_graphs(rank);
    test_team_size(rank);
    test_pin_worker();
    test_worker_cpus(rank);
    test_reduce(rank);
    test_failures(rank);
    test_walk(rank);
    test_leaving_at_once(rank);
    test_callers();
    test_early_inputs(rank);
    test_attention(rank);
    test_validate();
    ggml_backend_free(rank[0]);
    ggml_backend_free(rank[1]);
    printf("test-numa-tp: ok\n");
    return 0;
}
