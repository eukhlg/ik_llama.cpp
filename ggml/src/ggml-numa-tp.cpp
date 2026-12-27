//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
#ifdef GGML_NUMA_SHARD

#include "ggml-numa-tp.h"
#include "ggml-numa.h"
#include "ggml-numa-impl.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef GGML_USE_OPENMP
#include <omp.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

bool ggml_numa_tp_active() { return ggml_numa_tp_enabled(); }
bool ggml_numa_tp_requested_mode() { return ggml_numa_tp_requested(); }

static constexpr int    N_RANKS = GGML_NUMA_TP_RANKS;
static constexpr size_t ALIGN   = 64;

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__ARM_NEON)
    __asm__ __volatile__("isb\n");
#endif
}

// ---------------------------------------------------------------------------------------------- worker teams

bool ggml_numa_tp_check_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_NUMA_TP_CHECK"); return e && atoi(e) != 0; }();
    return on;
}

bool ggml_numa_tp_stats_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_NUMA_TP_STATS"); return e && atoi(e) != 0; }();
    return on || ggml_numa_tp_check_enabled();
}

struct ggml_numa_tp_teams;

namespace {

int env_int(const char * name, int value) {
    const char * e = getenv(name);
    return e && *e ? atoi(e) : value;
}

// How long a coordinator waits for the next graph before it sleeps, and the caller for the last rank. Waking a thread can
// take longer than the MTP layer. OpenMP workers spin as well between two graphs, by default for longer than this.
int64_t spin_us() {
    static const int64_t us = env_int("GGML_NUMA_TP_SPIN_US", 5000);
    return us;
}

// Lets one thread wait for a condition that others change with sequentially consistent stores, followed by notify().
struct event {
    template <typename F> void wait(F && done, int64_t spin) {
        if (spin > 0) {
            const int64_t end = ggml_time_us() + spin;
            do {
                for (int i = 0; i < 32; ++i) {
                    if (done()) return;
                    cpu_relax();
                }
            } while (ggml_time_us() < end);
        }
        std::unique_lock<std::mutex> lock(mutex);
        sleeping = true;
        cv.wait(lock, done);
        sleeping = false;
    }
    void notify() {
        if (!sleeping) return; // it has not looked at the condition yet, or it is spinning
        { std::lock_guard<std::mutex> lock(mutex); }
        cv.notify_all();
    }

private:
    std::atomic<bool> sleeping{false};
    std::mutex mutex;
    std::condition_variable cv;
};

// Worker 0 of a team stays pinned like the others while a graph runs. For rank 1 it is a coordinator thread, which
// sleeps when it has nothing to do for some time. For rank 0 it is the thread that evaluates the graph, so only one thread has to be
// woken (GGML_NUMA_TP_CALLER=0: rank 0 has a coordinator too).
struct rank_team {
    rank_team(int rank, bool coordinator) : rank(rank), coordinator(coordinator) {
        cpus = ggml_numa_rank_cpus(rank, &n_cpus);
        if (coordinator) thread = std::thread([this] { loop(); });
    }
    ~rank_team() {
        if (coordinator) {
            stop = true;
            start.notify();
            thread.join();
        }
        free(work);
    }

    // The calling thread is worker 0 while this exists.
    struct caller_scope {
        explicit caller_scope(rank_team & team) {
            GGML_ASSERT(!team.coordinator && !current());
            // OpenMP keeps workers for every thread that starts parallel regions: another caller has other workers
            if (team.owner != std::this_thread::get_id()) {
                team.owner = std::this_thread::get_id();
                team.size  = 0;
            }
            current() = &team;
#ifdef __gnu_linux__
            restore = pthread_getaffinity_np(pthread_self(), sizeof(affinity), &affinity) == 0;
#endif
            team.pin(0);
        }
        ~caller_scope() {
            current() = nullptr;
#ifdef __gnu_linux__
            if (restore) pthread_setaffinity_np(pthread_self(), sizeof(affinity), &affinity);
#endif
            ggml_numa_forget_pin();
        }
        caller_scope(const caller_scope &) = delete;
        caller_scope & operator=(const caller_scope &) = delete;
#ifdef __gnu_linux__
        cpu_set_t affinity;
        bool restore = false;
#endif
    };

    // on worker 0. False if the job threw
    bool run(const std::function<void()> & f) const noexcept {
        try {
            f();
            return true;
        } catch (const std::exception & e) {
            fprintf(stderr, "NUMA TP: rank %d failed: %s\n", rank, e.what());
        } catch (...) {
            fprintf(stderr, "NUMA TP: rank %d failed\n", rank);
        }
        return false;
    }

    // noexcept: after the first rank has started, nothing may stop the second one from starting
    void submit(std::function<void()> && f) noexcept {
        job  = std::move(f);
        busy = true;
        start.notify();
    }
    // false if the job threw
    bool wait() {
        finish.wait([this] { return !busy; }, spin_time());
        return !failed;
    }

    // on worker ith
    void pin(int ith) const {
        if (n_cpus > 0) ggml_numa_pin_worker(cpus[ith % n_cpus]);
    }

    // on worker 0: fn(ith, nth) on n workers
    template <typename F> void parallel(int n, F && fn) {
        if (region) { // all workers are waiting in `help`
            post([](void * f, int ith, int nth) { (*(std::remove_reference_t<F> *) f)(ith, nth); }, (void *) &fn);
            fn(0, region);
            wait_until([&] { return n_done.load(std::memory_order_acquire) == region - 1; });
            return;
        }
        start_region(n, fn);
    }

    template <typename F> void start_region(int n, F && fn) {
#ifdef GGML_USE_OPENMP
        if (n > 1) {
            #pragma omp parallel num_threads(n)
            {
                pin(omp_get_thread_num());
                fn(omp_get_thread_num(), omp_get_num_threads());
            }
            return;
        }
#endif
        (void) n;
        fn(0, 1);
    }

    // on worker 0: start the threads of a new team size
    void set_size(int n) {
        if (n == size) return;
        parallel(n, [this](int ith, int nth) { if (ith == 0) started = nth; });
        if (started != n) fprintf(stderr, "NUMA TP: rank %d runs %d threads instead of %d\n", rank, started, n);
        size = n;
        if (!ggml_numa_tp_stats_enabled()) return;
        const int n_test = 200;
        const int64_t t = ggml_time_us();
        for (int i = 0; i < n_test; ++i) parallel(n, [](int, int) {});
        region_us = n > 1 ? (double) (ggml_time_us() - t)/n_test : 0.0;
    }

    // ---- inside a region that all segments share. Worker 0 posts a job, or the end of its serial part, and the others
    // take every post once. A post waits until all of them have taken the last one.
    using job_t = void (*)(void *, int, int);
    void post(job_t f, void * data) {
        wait_until([&] { return n_done.load(std::memory_order_acquire) == region - 1; });
        n_done.store(0, std::memory_order_relaxed);
        job_f    = f;
        job_data = data;
        n_posts.store(n_posts.load(std::memory_order_relaxed) + 1, std::memory_order_release);
    }
    // until worker 0 posts the end, returns what it has posted with it
    void * help(int ith, uint32_t & seen) {
        for (;;) {
            wait_until([&] { return n_posts.load(std::memory_order_acquire) != seen; });
            ++seen;
            const job_t f = job_f;
            void * data = job_data;
            if (f) f(data, ith, region);
            n_done.fetch_add(1, std::memory_order_release);
            if (!f) return data;
        }
    }
    // Spin, but not for long if the workers do not have a CPU each.
    template <typename F> void wait_until(F && done) const {
        const int n_spin = size <= n_cpus ? 100000 : 200;
        for (int i = 0; !done(); ++i) {
            if (i < n_spin) cpu_relax();
            else std::this_thread::yield();
        }
    }

    // worker 0, before all workers start
    void open_shared_region() {
        region = size;
        n_posts.store(0, std::memory_order_relaxed);
        n_done.store(size - 1, std::memory_order_relaxed);
    }

    ggml_numa_tp_teams * teams = nullptr;
    int region = 0; // workers in the shared region, 0: there is none
    std::exception_ptr error; // of the serial part

    void * work_data(size_t n) {
        if (n > work_size) {
            free(work);
            work      = malloc(n);
            work_size = work ? n : 0;
        }
        return work;
    }

    const int       rank;
    const bool      coordinator;
    const int32_t * cpus    = nullptr;
    int             n_cpus  = 0;
    std::atomic<int> size{0};   // threads asked for, also read by the thread that waits for the team
    int             started = 0; // threads OpenMP gave

    // GGML_NUMA_TP_STATS=1
    ggml_numa_tp_segment_costs costs;
    double  region_us = 0; // an empty parallel region of the current size

private:
    // Do not take a CPU away from others if the team has more threads than CPUs.
    int64_t spin_time() const { return size <= n_cpus ? spin_us() : 0; }

    void loop() {
        current() = this;
        pin(0);
        for (;;) {
            start.wait([this] { return busy || stop; }, spin_time());
            if (!busy) return;
            failed = !run(job);
            job    = nullptr;
            busy   = false;
            finish.notify();
        }
    }

    alignas(ALIGN) std::atomic<uint32_t> n_posts{0};
    job_t  job_f    = nullptr;
    void * job_data = nullptr;
    alignas(ALIGN) std::atomic<int> n_done{0};

    alignas(ALIGN) void * work = nullptr;
    size_t work_size = 0;
    event start, finish;
    std::function<void()> job;
    std::atomic<bool> busy{false}, stop{false};
    bool failed = false;
    std::thread thread;
    std::thread::id owner; // the last caller, without a coordinator

public:
    // the team whose worker 0 is the calling thread
    static rank_team *& current() { static thread_local rank_team * t = nullptr; return t; }
};

// Two-sided barrier. A rank publishes its ticket and waits until the other one reached the same ticket.
struct alignas(ALIGN) ticket {
    std::atomic<uint64_t> value{0};
    char pad[ALIGN - sizeof(std::atomic<uint64_t>)];
};

}

struct ggml_numa_tp_teams {
    std::unique_ptr<rank_team> team[N_RANKS];
    ticket     arrived[N_RANKS];
    ticket     failed[N_RANKS]; // ticket from which on a rank does not compute any more, set before it arrives there
    std::atomic<bool> broken{false}; // a rank has left its job with an exception
    std::mutex run_mutex;   // one graph at a time: contexts share the CPUs
    ggml_numa_tp_teams() {
        const bool caller = env_int("GGML_NUMA_TP_CALLER", 1) != 0;
        for (int r = 0; r < N_RANKS; ++r) {
            team[r].reset(new rank_team(r, r > 0 || !caller));
            team[r]->teams = this;
        }
    }
};


static std::mutex g_teams_mutex;
static std::weak_ptr<ggml_numa_tp_teams> g_teams;

static std::shared_ptr<ggml_numa_tp_teams> get_teams() {
    std::lock_guard<std::mutex> lock(g_teams_mutex);
    auto teams = g_teams.lock();
    if (!teams) {
        teams   = std::make_shared<ggml_numa_tp_teams>();
        g_teams = teams;
    }
    return teams;
}

static void print_phase(const char * name, const ggml_numa_tp_phase_stats & p, const ggml_numa_tp_stats & s) {
    const double g = 1000.0*p.graphs;
    fprintf(stderr, "NUMA TP: %s: %lld graphs, %.2f tokens each, %.3f ms each; per graph %.1f segments, %.1f sums (%.1f KiB), %.1f copies (%.1f KiB)\n",
            name, (long long) p.graphs, (double) p.tokens/p.graphs, p.t_total_us/g, (double) p.segments/p.graphs, (double) p.reduces/p.graphs,
            p.reduce_bytes/1024.0/p.graphs, (double) p.copies/p.graphs, p.copy_bytes/1024.0/p.graphs);
    fprintf(stderr, "NUMA TP:   segments reused %lld, prepared %lld; %lld calls to pin a thread\n",
            (long long) p.plans_reused, (long long) p.plans_made, (long long) p.pin_calls);
    for (int r = 0; r < N_RANKS; ++r) {
        const auto & t = p.rank[r];
        const int64_t known = t.start + t.layers + t.head + t.plan + t.reduce + t.copy + t.arrive + t.leave + t.tail;
        fprintf(stderr, "NUMA TP:   rank %d: layers %.3f, output %.3f, plan %.3f, sum %.3f, copy %.3f, wait to start %.3f, for the other rank %.3f + %.3f, "
                "at the end %.3f, rest %.3f ms; %.1f parallel regions (about %.3f ms, inside layers and output), last worker of a shared region after %.3f ms\n",
                r, t.layers/g, t.head/g, t.plan/g, t.reduce/g, t.copy/g, t.start/g, t.arrive/g, t.leave/g, t.tail/g, (p.t_total_us - known)/g,
                (double) t.teams/p.graphs, t.teams*s.region_us[r]/g, t.late/g);
    }
}

void ggml_numa_tp_stats_print(ggml_backend_t rank0) {
    static const char * names[GGML_NUMA_TP_N_PHASES] = { "prefill", "decode", "verification", "replay", "MTP warmup", "MTP update", "MTP draft", "other" };
    auto & s = ggml_numa_tp_stats_get(rank0);
    bool any = false;
    for (int i = 0; i < GGML_NUMA_TP_N_PHASES; ++i) {
        if (!s.phase[i].graphs) continue;
        any = true;
        print_phase(names[i], s.phase[i], s);
    }
    if (!any) return;
    for (int r = 0; r < N_RANKS; ++r) {
        fprintf(stderr, "NUMA TP: rank %d: node %d, %d threads, empty parallel region %.1f us\n", r, ggml_numa_node_id(r), s.n_threads[r], s.region_us[r]);
    }
    if (s.routing_checked || s.routing_missing) {
        fprintf(stderr, "NUMA TP: routing: %lld tensors compared, %lld differ, %lld missing\n",
                (long long) s.routing_checked, (long long) s.routing_different, (long long) s.routing_missing);
    }
    ggml_numa_tp_stats_reset(rank0);
}

void ggml_numa_tp_stats_reset(ggml_backend_t rank0) {
    auto & s = ggml_numa_tp_stats_get(rank0);
    auto * profile = s.profile;
    s = {};
    s.profile = profile;
}

bool ggml_numa_tp_profile::build_path(int64_t t_start, int64_t t_end) {
    path.clear();
    wall_ns = t_end - t_start;
    if (syncs[0].size() != syncs[1].size() || end[0] == 0 || end[1] == 0 || !submitted[0] || !submitted[1]) return false;
    const size_t n_sync = syncs[0].size();
    for (int r = 0; r < N_RANKS; ++r) {
        wait_ns[r] = 0;
        for (const auto & s : syncs[r]) wait_ns[r] += s.after - s.before;
    }
    auto arrival = [&](int r, size_t i) { return i < n_sync ? syncs[r][i].before : end[r]; };
    int64_t released = t_start; // when the last rank reached the previous point
    for (size_t i = 0; i <= n_sync; ++i) {
        const int     r     = arrival(1, i) > arrival(0, i) ? 1 : 0;
        const int64_t start = i ? syncs[r][i - 1].after : begin[r];
        const int     first = i ? syncs[r][i - 1].n_entries : 0;
        const int     last  = i < n_sync ? syncs[r][i].n_entries : n[r];
        int64_t rest = arrival(r, i) - start;
        if (i == 0) {
            path.push_back({nullptr, SUBMIT, 0, 0, submitted[r] - released, 0});
            released = submitted[r];
        }
        path.push_back({nullptr, i ? SYNC : WAKE, 0, 0, start - released, 0});
        for (int j = first; j < last; ++j) {
            path.push_back(rank[r][j]);
            rest -= rank[r][j].work_ns + rank[r][j].wait_ns;
        }
        path.push_back({nullptr, DISPATCH, 0, 0, rest, 0});
        released = arrival(r, i);
    }
    path.push_back({nullptr, FINISH, 0, 0, t_end - released, 0});
    return true;
}

void ggml_numa_tp_stats_begin(ggml_backend_t rank0, ggml_numa_tp_phase phase, int n_tokens) {
    auto & s = ggml_numa_tp_stats_get(rank0);
    s.next = phase;
    s.phase[phase].tokens += n_tokens;
}

bool ggml_numa_tp_is_head(const ggml_tensor * node) {
    // a tied output layer keeps the name of the embeddings
    return node->op == GGML_OP_MUL_MAT && (!strncmp(node->src[0]->name, "output", 6) || !strncmp(node->src[0]->name, "token_embd", 10));
}

ggml_numa_tp_segment_costs ggml_numa_tp_take_costs() {
    return std::exchange(rank_team::current()->costs, {});
}

// ----------------------------------------------------------------------------------------------- rank memory

struct rank_buft_context {
    int rank;
    std::string name;
};

GGML_CALL static const char * rank_buft_name(ggml_backend_buffer_type_t buft) {
    return ((rank_buft_context *) buft->context)->name.c_str();
}

int ggml_backend_buft_numa_rank(ggml_backend_buffer_type_t buft) {
    return buft && buft->iface.get_name == rank_buft_name ? ((rank_buft_context *) buft->context)->rank : -1;
}

GGML_CALL static const char * rank_buffer_name(ggml_backend_buffer_t buffer) { return rank_buft_name(buffer->buft); }
GGML_CALL static void rank_buffer_free(ggml_backend_buffer_t buffer) { ggml_numa_free(buffer->context, buffer->size); }
GGML_CALL static void * rank_buffer_base(ggml_backend_buffer_t buffer) { return buffer->context; }

// memcpy, on the whole team when its worker 0 copies a large block
static void team_copy(void * dst, const void * src, size_t size) {
    rank_team * team = rank_team::current();
    if (!team || team->size < 2 || size < (256u << 10)) {
        memcpy(dst, src, size);
        return;
    }
    team->parallel(team->size, [=](int ith, int nth) {
        const size_t a = size * ith / nth / ALIGN * ALIGN;
        const size_t b = ith == nth - 1 ? size : size * (ith + 1) / nth / ALIGN * ALIGN;
        memcpy((char *) dst + a, (const char *) src + a, b - a);
    });
}

GGML_CALL static void rank_buffer_memset_tensor(ggml_backend_buffer_t, ggml_tensor * t, uint8_t value, size_t offset, size_t size) {
    memset((char *) t->data + offset, value, size);
}
GGML_CALL static void rank_buffer_set_tensor(ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t offset, size_t size) {
    team_copy((char *) t->data + offset, data, size);
}
GGML_CALL static void rank_buffer_get_tensor(ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t offset, size_t size) {
    team_copy(data, (const char *) t->data + offset, size);
}
GGML_CALL static bool rank_buffer_cpy_tensor(ggml_backend_buffer_t, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_host(src->buffer) || ggml_backend_buft_numa_rank(src->buffer->buft) >= 0) {
        team_copy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;
}
GGML_CALL static void rank_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    memset(buffer->context, value, buffer->size);
}

static ggml_backend_buffer_i rank_buffer_i = {
    /* .get_name      = */ rank_buffer_name,
    /* .free_buffer   = */ rank_buffer_free,
    /* .get_base      = */ rank_buffer_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ rank_buffer_memset_tensor,
    /* .set_tensor    = */ rank_buffer_set_tensor,
    /* .get_tensor    = */ rank_buffer_get_tensor,
    /* .cpy_tensor    = */ rank_buffer_cpy_tensor,
    /* .clear         = */ rank_buffer_clear,
    /* .reset         = */ nullptr,
};

// Fault the pages in on the rank's CPUs. The binding already decides where the data goes, but page tables
// follow the thread that touches a page first.
static void prefault(int rank, void * data, size_t size) {
    int n_cpu = 0;
    const int32_t * cpus = ggml_numa_rank_cpus(rank, &n_cpu);
    const size_t page = ggml_numa_page_size();
    const int n = (int) std::min<size_t>(std::max(1, n_cpu), (size + (64u << 20) - 1) >> 26);
    auto touch = [=](int i) {
        volatile char * p = (volatile char *) data;
        for (size_t o = size / page * i / n * page, e = i == n - 1 ? size : size / page * (i + 1) / n * page; o < e; o += page) p[o] = 0;
    };
    std::vector<std::thread> workers(n);
    for (int i = 0; i < n; ++i) {
        try {
            workers[i] = std::thread([=] {
                if (n_cpu > 0) ggml_numa_pin_worker(cpus[i % n_cpu]);
                touch(i);
            });
        } catch (const std::system_error &) {
            touch(i); // no more threads: only the page tables may end up on the other node
        }
    }
    for (auto & w : workers) if (w.joinable()) w.join();
}

// Faulting in more than a node has does not fail, it wakes the OOM killer: the memory is bound to the node.
static bool rank_has_memory(int rank, size_t size) {
    const size_t avail = ggml_numa_node_available(rank); // 0: unknown
    if (size <= SIZE_MAX/2 && (avail == 0 || size + size/16 <= avail)) return true;
    fprintf(stderr, "NUMA TP: rank %d (node %d) needs %.2f MiB, %.2f MiB available\n",
            rank, ggml_numa_node_id(rank), size/1048576., avail/1048576.);
    return false;
}

GGML_CALL static ggml_backend_buffer_t rank_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    const int rank = ggml_backend_buft_numa_rank(buft);
    size = std::max<size_t>(size, 1);
    if (!rank_has_memory(rank, size)) return nullptr;
    void * data = ggml_numa_alloc(size, rank);
    if (!data) {
        fprintf(stderr, "%s: failed to allocate %zu bytes for NUMA rank %d (node %d)\n", __func__, size, rank, ggml_numa_node_id(rank));
        return nullptr;
    }
    prefault(rank, data, size);
    return ggml_backend_buffer_init(buft, rank_buffer_i, data, size);
}
GGML_CALL static size_t rank_buft_alignment(ggml_backend_buffer_type_t) { return ALIGN; }
GGML_CALL static bool rank_buft_is_host(ggml_backend_buffer_type_t) { return false; }

ggml_backend_buffer_type_t ggml_backend_numa_rank_buffer_type(int rank) {
    static ggml_backend_buffer_type types[N_RANKS] = {};
    static const bool init = [] {
        for (int r = 0; r < N_RANKS; ++r) {
            types[r] = {
                /* .iface = */ {
                    /* .get_name       = */ rank_buft_name,
                    /* .alloc_buffer   = */ rank_buft_alloc,
                    /* .get_alignment  = */ rank_buft_alignment,
                    /* .get_max_size   = */ nullptr,
                    /* .get_alloc_size = */ nullptr,
                    /* .is_host        = */ rank_buft_is_host,
                },
                /* .context = */ new rank_buft_context{r, "NUMA" + std::to_string(r)},
            };
        }
        return true;
    }();
    (void) init;
    GGML_ASSERT(rank >= 0 && rank < N_RANKS);
    return &types[rank];
}

// ----------------------------------------------------------------------------- partitioned tensors (parents)

struct split_buffer_context {
    ggml_backend_buffer_t rank[N_RANKS] = {nullptr, nullptr};
};

GGML_CALL static const char * split_buft_name(ggml_backend_buffer_type_t) { return "NUMA_TP"; }
GGML_CALL static const char * split_buffer_name(ggml_backend_buffer_t) { return "NUMA_TP"; }
bool ggml_backend_buffer_is_numa_split(ggml_backend_buffer_t buffer) {
    return buffer && buffer->iface.get_name == split_buffer_name;
}
GGML_CALL static void split_buffer_free(ggml_backend_buffer_t buffer) {
    auto ctx = (split_buffer_context *) buffer->context;
    for (auto b : ctx->rank) if (b) ggml_backend_buffer_free(b);
    delete ctx;
}
// parents have no storage: the address only satisfies the allocator and is never read
GGML_CALL static void * split_buffer_base(ggml_backend_buffer_t) { return (void *) 0x1000; }

GGML_CALL static void split_buffer_set_tensor(ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0 && size == ggml_nbytes(t) && "partitioned tensors are set as a whole");
    ggml_numa_tp_load(t, [data](void * dst, size_t o, size_t n) { memcpy(dst, (const char *) data + o, n); }, 1u << 20);
}
GGML_CALL static void split_buffer_get_tensor(ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t offset, size_t size) {
    if (!ggml_numa_tp_gather(t, data, offset, size)) GGML_ABORT("NUMA TP: cannot read %s", t->name);
}
GGML_CALL static void split_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    for (auto b : ((split_buffer_context *) buffer->context)->rank) if (b) ggml_backend_buffer_clear(b, value);
}

static ggml_backend_buffer_i split_buffer_i = {
    /* .get_name      = */ split_buffer_name,
    /* .free_buffer   = */ split_buffer_free,
    /* .get_base      = */ split_buffer_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ nullptr,
    /* .set_tensor    = */ split_buffer_set_tensor,
    /* .get_tensor    = */ split_buffer_get_tensor,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ split_buffer_clear,
    /* .reset         = */ nullptr,
};

GGML_CALL static ggml_backend_buffer_t split_buft_alloc(ggml_backend_buffer_type_t, size_t) {
    GGML_ABORT("NUMA_TP buffers are allocated per context (ggml_backend_numa_split_alloc_ctx_tensors)");
}
GGML_CALL static size_t split_buft_alignment(ggml_backend_buffer_type_t) { return ALIGN; }
GGML_CALL static bool split_buft_is_host(ggml_backend_buffer_type_t) { return false; }

ggml_backend_buffer_type_t ggml_backend_numa_split_buffer_type() {
    static ggml_backend_buffer_type type = {
        /* .iface = */ {
            /* .get_name       = */ split_buft_name,
            /* .alloc_buffer   = */ split_buft_alloc,
            /* .get_alignment  = */ split_buft_alignment,
            /* .get_max_size   = */ nullptr,
            /* .get_alloc_size = */ nullptr,
            /* .is_host        = */ split_buft_is_host,
        },
        /* .context = */ nullptr,
    };
    return &type;
}

// calls fn(rank tensor, rank) for the partitions listed by the parents of ctx
template <typename F> static bool for_each_partition(const ggml_context * ctx, F && fn) {
    std::vector<const ggml_tensor *> parts;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (!t->extra) continue;
        auto s = (const ggml_split_tensor_t *) t->extra;
        if (s->n_device != N_RANKS) {
            fprintf(stderr, "NUMA TP: %s is split for %d devices\n", t->name, s->n_device);
            return false;
        }
        for (int r = 0; r < N_RANKS; ++r) {
            if (!s->splits[r]) continue;
            parts.push_back(s->splits[r]);
            fn(s->splits[r], r);
        }
    }
    std::sort(parts.begin(), parts.end());
    if (std::adjacent_find(parts.begin(), parts.end()) != parts.end()) {
        fprintf(stderr, "NUMA TP: a rank tensor belongs to two parents\n");
        return false;
    }
    bool ok = true;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->extra || t->view_src || std::binary_search(parts.begin(), parts.end(), (const ggml_tensor *) t)) continue;
        fprintf(stderr, "NUMA TP: tensor %s has no partition for two CPU ranks\n", t->name);
        ok = false;
    }
    return ok;
}

bool ggml_backend_numa_split_plan(const ggml_context * ctx, size_t size[N_RANKS]) {
    for (int r = 0; r < N_RANKS; ++r) size[r] = 0;
    bool overflow = false;
    const bool ok = for_each_partition(ctx, [&](const ggml_tensor * t, int r) {
        const size_t n = GGML_PAD(ggml_nbytes(t), ALIGN);
        overflow |= n < ggml_nbytes(t) || size[r] > SIZE_MAX - n;
        size[r] += n;
    });
    if (overflow) fprintf(stderr, "NUMA TP: rank buffer size overflows\n");
    return ok && !overflow;
}

ggml_backend_buffer_t ggml_backend_numa_split_alloc_ctx_tensors(ggml_context * ctx) {
    size_t size[N_RANKS];
    if (!ggml_backend_numa_split_plan(ctx, size)) return nullptr;
    for (int r = 0; r < N_RANKS; ++r) {
        if (!rank_has_memory(r, size[r])) return nullptr; // before the first rank has faulted its pages in
    }

    std::unique_ptr<split_buffer_context> bctx(new split_buffer_context);
    size_t total = 0;
    for (int r = 0; r < N_RANKS; ++r) {
        if (size[r] == 0) continue;
        bctx->rank[r] = ggml_backend_buft_alloc_buffer(ggml_backend_numa_rank_buffer_type(r), size[r]);
        if (!bctx->rank[r]) {
            for (auto b : bctx->rank) if (b) ggml_backend_buffer_free(b);
            return nullptr;
        }
        ggml_backend_buffer_set_usage(bctx->rank[r], GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        total += size[r];
    }
    size_t used[N_RANKS] = {0, 0};
    for_each_partition(ctx, [&](ggml_tensor * t, int r) {
        t->buffer = bctx->rank[r];
        t->data   = (char *) ggml_backend_buffer_get_base(t->buffer) + used[r];
        used[r]  += GGML_PAD(ggml_nbytes(t), ALIGN);
    });
    ggml_backend_buffer_t buffer = ggml_backend_buffer_init(ggml_backend_numa_split_buffer_type(), split_buffer_i, bctx.release(), total);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->extra) {
            t->buffer = buffer;
            t->data   = split_buffer_base(buffer);
        }
    }
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src && !t->buffer) {
            t->buffer = t->view_src->buffer;
            t->data   = (char *) t->view_src->data + t->view_offs;
        }
    }
    return buffer;
}

// -------------------------------------------------------------------------------- cutting and joining tensors

namespace {
struct cut {                      // one piece of a row or of a slab
    int     rank;
    int64_t src, dst, n;          // elements (dim 0), rows (dim 1) or slabs (dim 2)
};
}

// Bytes of n elements inside a row, without the per-row header some types have (every rank keeps its own copy)
static size_t cut_bytes(const ggml_tensor * t, int64_t n) {
    const auto traits = ggml_internal_get_type_traits(t->type);
    return n / traits.blck_size * traits.type_size;
}

// types whose data mixes 4, 8 or 16 consecutive rows
static bool is_interleaved(ggml_type type) {
    const std::string name = ggml_type_name(type);
    const size_t pos = name.rfind("_r");
    return pos != std::string::npos && pos + 2 < name.size() && name.find_first_not_of("0123456789", pos + 2) == std::string::npos;
}

// The pieces of the split dimension, in source order per rank. Checked: they cover it once and match the ranks.
static std::vector<cut> make_cuts(const ggml_tensor * parent) {
    auto fail = [parent](const char * why) {
        return std::runtime_error(std::string("NUMA TP: cannot split ") + parent->name + " (" + ggml_type_name(parent->type) + "): " + why);
    };
    auto s = (const ggml_split_tensor_t *) parent->extra;
    if (!s || s->n_device != N_RANKS) throw fail("no partition for two ranks");
    const int dim = s->split_dim;
    const auto traits = ggml_internal_get_type_traits(parent->type);
    if (dim > 2 || parent->ne[3] != 1) throw fail("unsupported split dimension");
    if (!ggml_is_contiguous(parent)) throw fail("not contiguous");
    if (is_interleaved(parent->type)) throw fail("its rows are interleaved, use a file with the plain type");
    if (dim == 0) {
        // Every rank gets its own copy of the row header, so it must not depend on the length of the row.
        const bool shared_header = parent->type == GGML_TYPE_IQ4_KS || parent->type == GGML_TYPE_IQ5_KS ||
                                   parent->type == GGML_TYPE_IQ4_KSS || parent->type == GGML_TYPE_IQ2_KS;
        if ((traits.row_meta_size > 0 && !shared_header) ||
            ggml_row_size(parent->type, parent->ne[0]) != traits.row_meta_size + cut_bytes(parent, parent->ne[0])) {
            throw fail("the blocks of a row are not independent");
        }
    }

    // rows interleaved between fused weights: list of (first, count) per rank
    const std::vector<std::vector<std::pair<int, int>>> * ranges = nullptr;
    memcpy(&ranges, parent->op_params, sizeof(ranges));

    std::vector<cut> cuts;
    int64_t next = 0;
    for (int r = 0; r < N_RANKS; ++r) {
        const ggml_tensor * t = s->splits[r];
        if (!t) continue;
        if (t->type != parent->type) throw fail("the rank tensor has another type, for example after run-time repacking");
        for (int d = 0; d < 3; ++d) {
            if (d != dim && t->ne[d] != parent->ne[d]) throw fail("the rank tensor has another shape");
        }
        if (dim < 0) {
            cuts.push_back({r, 0, 0, 1});
            continue;
        }
        if (ranges) {
            int64_t dst = 0;
            for (auto [first, count] : ranges->at(r)) {
                cuts.push_back({r, first, dst, count});
                dst += count;
            }
            if (dst != t->ne[dim]) throw fail("ranges do not match the rank tensor");
        } else {
            cuts.push_back({r, next, 0, t->ne[dim]});
            next += t->ne[dim];
        }
    }
    if (dim < 0) return cuts;

    std::vector<cut> sorted = cuts;
    std::sort(sorted.begin(), sorted.end(), [](const cut & a, const cut & b) { return a.src < b.src; });
    int64_t end = 0;
    for (auto & c : sorted) {
        if (c.src != end || c.n <= 0) throw fail("the ranks do not cover the tensor exactly once");
        if (dim == 0 && (c.src % traits.blck_size || c.n % traits.blck_size || c.dst % traits.blck_size)) throw fail("not a whole number of blocks");
        end += c.n;
    }
    if (end != parent->ne[dim]) throw fail("the ranks do not cover the tensor exactly once");
    return cuts;
}

size_t ggml_numa_tp_load(const ggml_tensor * parent, const ggml_numa_tp_read & read, size_t max_staging) {
    const auto cuts = make_cuts(parent);
    auto s = (const ggml_split_tensor_t *) parent->extra;
    const size_t row = parent->nb[1];

    if (s->split_dim < 0) {
        // both ranks get their own copy, read once
        const void * first = nullptr;
        for (auto & c : cuts) {
            void * dst = s->splits[c.rank]->data;
            if (first) memcpy(dst, first, ggml_nbytes(parent)); else read(dst, 0, ggml_nbytes(parent));
            first = dst;
        }
        return 0;
    }
    if (s->split_dim == 2) {
        for (auto & c : cuts) read((char *) s->splits[c.rank]->data + c.dst*parent->nb[2], c.src*parent->nb[2], c.n*parent->nb[2]);
        return 0;
    }
    if (s->split_dim == 1) {
        for (int64_t i2 = 0; i2 < parent->ne[2]; ++i2) {
            for (auto & c : cuts) {
                const ggml_tensor * t = s->splits[c.rank];
                read((char *) t->data + i2*t->nb[2] + c.dst*row, i2*parent->nb[2] + c.src*row, c.n*row);
            }
        }
        return 0;
    }
    const size_t meta = ggml_internal_get_type_traits(parent->type).row_meta_size;
    const int64_t nrows = ggml_nrows(parent);
    const int64_t step  = std::min<int64_t>(nrows, std::max<int64_t>(1, max_staging / row));
    std::vector<char> staging(step * row);
    for (int64_t ir = 0; ir < nrows; ir += step) {
        const int64_t n = std::min(step, nrows - ir);
        read(staging.data(), ir*row, n*row);
        for (auto & c : cuts) {
            const ggml_tensor * t = s->splits[c.rank];
            const size_t src = meta + cut_bytes(parent, c.src), dst = meta + cut_bytes(parent, c.dst), size = cut_bytes(parent, c.n);
            for (int64_t i = 0; i < n; ++i) {
                char * out = (char *) t->data + (ir + i)*t->nb[1];
                if (meta && c.dst == 0) memcpy(out, staging.data() + i*row, meta);
                memcpy(out + dst, staging.data() + i*row + src, size);
            }
        }
    }
    return staging.size();
}

bool ggml_numa_tp_can_gather(const ggml_tensor * parent) {
    try {
        return !make_cuts(parent).empty();
    } catch (const std::exception &) {
        return false;
    }
}

bool ggml_numa_tp_gather(const ggml_tensor * parent, void * dst, size_t offset, size_t size) {
    const size_t total = ggml_nbytes(parent);
    if (offset > total || size > total - offset) {
        fprintf(stderr, "NUMA TP: read outside of %s\n", parent->name);
        return false;
    }
    std::vector<cut> cuts;
    try {
        cuts = make_cuts(parent); // compares the types and shapes of the ranks with the parent
    } catch (const std::exception & e) {
        fprintf(stderr, "%s; it cannot be read back\n", e.what());
        return false;
    }
    if (cuts.empty()) return false;
    // copies the requested part of n bytes that start at `at` in the unsplit tensor
    auto copy = [&](size_t at, const char * from, size_t n) {
        const size_t lo = std::max(at, offset), hi = std::min(at + n, offset + size);
        if (lo < hi) memcpy((char *) dst + (lo - offset), from + (lo - at), hi - lo);
    };
    auto s = (const ggml_split_tensor_t *) parent->extra;
    const size_t row = parent->nb[1];
    if (s->split_dim < 0) {
        copy(0, (const char *) s->splits[cuts.front().rank]->data, total);
        return true;
    }
    const size_t meta = ggml_internal_get_type_traits(parent->type).row_meta_size;
    const int64_t row0 = offset/row, row1 = std::min<int64_t>(ggml_nrows(parent), (offset + size + row - 1)/row);
    for (auto & c : cuts) {
        const ggml_tensor * t = s->splits[c.rank];
        const char * data = (const char *) t->data;
        if (s->split_dim == 2) {
            copy(c.src*parent->nb[2], data + c.dst*parent->nb[2], c.n*parent->nb[2]);
        } else if (s->split_dim == 1) {
            for (int64_t i2 = 0; i2 < parent->ne[2]; ++i2) copy(i2*parent->nb[2] + c.src*row, data + i2*t->nb[2] + c.dst*row, c.n*row);
        } else {
            for (int64_t ir = row0; ir < row1; ++ir) {
                const char * in = data + ir*t->nb[1];
                if (meta) copy(ir*row, in, meta);
                copy(ir*row + meta + cut_bytes(parent, c.src), in + meta + cut_bytes(parent, c.dst), cut_bytes(parent, c.n));
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------- rank backend

// What a segment computes, kept while its graph is reused. The scheduler gives every graph it splits new ids, so an
// entry can only be used for the nodes it was made from. Data pointers are read from the nodes, not kept here.
struct ggml_numa_tp_prepared {
    ggml_numa_tp_prepared() = default;
    ggml_numa_tp_prepared(const ggml_numa_tp_prepared &) = delete;

    std::vector<ggml_tensor *> nodes;
    int    n_nodes = 0;    // of the segment, before filtering
    int    n_threads = 0;  // asked for
    int    n_tasks = 0;    // needed at most
    size_t work_size = 0;

    // in a shared region, set for every evaluation
    ggml_cgraph graph;
    ggml_cplan  cplan;
    ggml_status status;
    struct alignas(ALIGN) line { char data[ALIGN]; };
    std::vector<line> run;
    ggml_graph_run * state() { return (ggml_graph_run *) run.data(); }
};

namespace {
struct rank_backend_context {
    int rank = 0;
    int n_threads = 1;
    std::string name;
    ggml_abort_callback abort_callback = nullptr;
    void * abort_callback_data = nullptr;
    std::shared_ptr<ggml_numa_tp_teams> teams;
    std::unordered_map<uint64_t, ggml_numa_tp_prepared> plans; // by graph id
    std::deque<ggml_numa_tp_prepared> once; // of the current evaluation, for graphs without an id
    ggml_numa_tp_stats stats; // rank 0 only
};
}

ggml_numa_tp_stats & ggml_numa_tp_stats_get(ggml_backend_t rank0) {
    GGML_ASSERT(ggml_backend_numa_rank(rank0) == 0);
    return ((rank_backend_context *) rank0->context)->stats;
}

GGML_CALL static const char * rank_backend_name(ggml_backend_t backend) { return ((rank_backend_context *) backend->context)->name.c_str(); }
GGML_CALL static void rank_backend_free(ggml_backend_t backend) {
    delete (rank_backend_context *) backend->context;
    delete backend;
}
GGML_CALL static ggml_backend_buffer_type_t rank_backend_buft(ggml_backend_t backend) {
    return ggml_backend_numa_rank_buffer_type(((rank_backend_context *) backend->context)->rank);
}

// op_params[3] == 1: the node only groups partial results that are summed later
bool ggml_numa_tp_is_reduce(const ggml_tensor * node) { return node->op == GGML_OP_REDUCE && node->op_params[3] != 1; }

const ggml_tensor * ggml_numa_tp_find_unsupported(const ggml_cgraph * graph) {
    auto in_parent = [](const ggml_tensor * t) {
        while (t->view_src) t = t->view_src;
        return ggml_backend_buffer_is_numa_split(t->buffer);
    };
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
            node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) continue;
        if (in_parent(node)) return node;
        for (auto src : node->src) if (src && in_parent(src)) return node;
    }
    return nullptr;
}

// The scheduler starts a new segment at every reduction, so it can only be the first node. The executor has
// done it already when the segment runs. False if there is one in the middle.
static bool plan_segment(const ggml_cgraph * graph, int n_threads, ggml_numa_tp_prepared & plan) {
    plan.nodes.clear();
    plan.nodes.reserve(graph->n_nodes);
    // Neither reductions nor FAKE_CPY, which names a result that is already in place, reach the CPU kernels.
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];
        if (node->op == GGML_OP_FAKE_CPY || node->op == GGML_OP_REDUCE) {
            if (i > 0 && ggml_numa_tp_is_reduce(node)) return false; // see ggml_numa_tp_validate
            continue;
        }
        plan.nodes.push_back(node);
    }
    plan.n_nodes   = graph->n_nodes;
    plan.n_threads = n_threads;
    if (plan.nodes.empty()) return true;
    ggml_cgraph local = *graph;
    local.nodes   = plan.nodes.data();
    local.n_nodes = (int) plan.nodes.size();
    const ggml_cplan cplan = ggml_graph_plan(&local, n_threads);
    plan.n_tasks   = cplan.n_threads;
    plan.work_size = cplan.work_size;
    return true;
}

// The plan of a graph, made if there is none. NULL if the graph cannot be computed.
static ggml_numa_tp_prepared * get_plan(rank_backend_context * ctx, rank_team * team, const ggml_cgraph * graph, ggml_numa_tp_prepared * plan) {
    if (graph->uid) plan = &ctx->plans[graph->uid];
    const bool reused = plan->n_threads == ctx->n_threads && plan->n_nodes == graph->n_nodes;
    if (!reused && !plan_segment(graph, ctx->n_threads, *plan)) {
        plan->n_threads = 0;
        return nullptr;
    }
    (reused ? team->costs.plans_reused : team->costs.plans_made)++;
    return plan;
}

static ggml_cplan make_cplan(const rank_backend_context * ctx, const rank_team * team, const ggml_numa_tp_prepared & plan) {
    ggml_cplan cplan = {};
    // Keep the team at its size: OpenMP ends the workers a smaller team does not need, and new ones cost time.
    // They would also inherit the single CPU of worker 0, so every worker checks its CPU in each graph.
    cplan.n_threads           = plan.n_tasks > 1 ? team->size.load() : plan.n_tasks;
    cplan.cpu_affinity        = team->cpus;
    cplan.n_cpu_affinity      = team->n_cpus;
    cplan.work_size           = plan.work_size;
    cplan.abort_callback      = ctx->abort_callback;
    cplan.abort_callback_data = ctx->abort_callback_data;
    return cplan;
}

static void drop_old_plans(rank_backend_context * ctx) {
    if (ctx->plans.size() >= 1024) ctx->plans.clear(); // nearly all belong to graphs that are gone
}

static ggml_status compute_on_team(rank_backend_context * ctx, rank_team * team, ggml_cgraph * graph) {
    const bool timed = ggml_numa_tp_stats_enabled();
    const int64_t t_start = timed ? ggml_time_us() : 0, t_profile = ggml_compute_profile_on() ? ggml_time_ns() : 0;

    ggml_numa_tp_prepared once; // graphs without an id
    drop_old_plans(ctx);
    ggml_numa_tp_prepared * plan = get_plan(ctx, team, graph, &once);
    if (!plan) return GGML_STATUS_FAILED;
    if (plan->nodes.empty()) return GGML_STATUS_SUCCESS;
    ggml_cgraph local = *graph;
    local.nodes   = plan->nodes.data();
    local.n_nodes = (int) plan->nodes.size();

    team->set_size(ctx->n_threads);
    ggml_cplan cplan = make_cplan(ctx, team, *plan);
    if (cplan.work_size) {
        cplan.work_data = (uint8_t *) team->work_data(cplan.work_size);
        if (!cplan.work_data) return GGML_STATUS_ALLOC_FAILED;
    }
    if (timed) {
        team->costs.t_plan_us += ggml_time_us() - t_start;
        team->costs.regions   += cplan.n_threads > 1;
    }
    if (t_profile) ggml_compute_profile_add(ggml_numa_tp_profile::PLAN, t_profile);
    return ggml_graph_compute(&local, &cplan);
}

ggml_status ggml_numa_tp_prepare(ggml_backend_t backend, const std::vector<const ggml_cgraph *> & graphs, std::vector<ggml_numa_tp_prepared *> & prepared) {
    auto ctx = (rank_backend_context *) backend->context;
    rank_team * team = rank_team::current();
    GGML_ASSERT(team && team->rank == ctx->rank);
    const int64_t t_start = ggml_numa_tp_stats_enabled() ? ggml_time_us() : 0, t_profile = ggml_compute_profile_on() ? ggml_time_ns() : 0;
    drop_old_plans(ctx);
    ctx->once.clear();
    prepared.assign(graphs.size(), nullptr);
    size_t work_size = 0;
    for (size_t i = 0; i < graphs.size(); ++i) {
        if (!graphs[i]) continue;
        if (!graphs[i]->uid) ctx->once.emplace_back();
        ggml_numa_tp_prepared * plan = get_plan(ctx, team, graphs[i], graphs[i]->uid ? nullptr : &ctx->once.back());
        if (!plan) return GGML_STATUS_FAILED;
        work_size   = std::max(work_size, plan->work_size);
        prepared[i] = plan;
    }
    uint8_t * work = (uint8_t *) team->work_data(work_size);
    if (work_size && !work) return GGML_STATUS_ALLOC_FAILED;
    for (size_t i = 0; i < graphs.size(); ++i) {
        if (!graphs[i]) continue;
        ggml_numa_tp_prepared & plan = *prepared[i];
        plan.graph   = *graphs[i];
        plan.graph.nodes     = plan.nodes.data();
        plan.graph.n_nodes   = (int) plan.nodes.size();
        plan.cplan   = make_cplan(ctx, team, plan);
        plan.cplan.work_data = work;
        plan.status  = GGML_STATUS_SUCCESS;
        plan.run.resize((ggml_graph_run_size() + ALIGN - 1)/ALIGN);
        ggml_graph_run_init(plan.state(), &plan.graph, &plan.cplan, plan.cplan.n_threads);
    }
    if (t_start) team->costs.t_plan_us += ggml_time_us() - t_start;
    if (t_profile) ggml_compute_profile_add(ggml_numa_tp_profile::PLAN, t_profile);
    return GGML_STATUS_SUCCESS;
}

static void sum_range(ggml_tensor * node, int64_t i0, int64_t i1) {
    float * a = (float *) node->src[0]->data;
    float * b = (float *) node->src[1]->data;
    for (int64_t i = i0; i < i1; ++i) {
        const float sum = a[i] + b[i];
        a[i] = sum;
        b[i] = sum;
    }
}

static const ggml_tensor * root_of(const ggml_tensor * t) {
    while (t->view_src) t = t->view_src;
    return t;
}

static bool overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    const char * pa = (const char *) a->data, * pb = (const char *) b->data;
    return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
}

// Why this sum cannot be computed, NULL if it can.
static const char * reduce_error(const ggml_tensor * node, bool allocated) {
    const ggml_tensor * part[N_RANKS] = { node->src[0], node->src[1] };
    if (node->op_params[0] != GGML_OP_ADD) return "only sums are supported";
    if (node->op_params[1] != N_RANKS || node->op_params[2] != N_RANKS || node->op_params[4] != 0 || !part[0] || !part[1]) {
        return "both ranks must hold a partial result";
    }
    for (auto t : part) {
        if (t->type != GGML_TYPE_F32) return "a partial result is not FP32";
        if (!ggml_is_contiguous(t)) return "a partial result is not contiguous";
        if (!ggml_are_same_shape(t, node)) return "the partial results have different shapes";
    }
    if (!allocated || ggml_is_empty(node)) return nullptr; // empty: a batch without outputs
    for (int r = 0; r < N_RANKS; ++r) {
        ggml_backend_buffer_t buffer = root_of(part[r])->buffer;
        if (!buffer || !part[r]->data) return "a partial result has no memory";
        if (ggml_backend_buft_numa_rank(ggml_backend_buffer_get_type(buffer)) != r) return "a partial result is not in the memory of its rank";
        const char * base = (const char *) ggml_backend_buffer_get_base(buffer), * data = (const char *) part[r]->data;
        const size_t size = ggml_backend_buffer_get_size(buffer), n = ggml_nbytes(part[r]);
        if (data < base || n > size || (size_t) (data - base) > size - n) return "a partial result is outside of its buffer";
    }
    if (overlaps(part[0], part[1])) return "the partial results overlap";
    if (node->data != part[0]->data && node->data != part[1]->data) return "the result does not alias a partial result";
    return nullptr;
}

// The last node that writes to the memory of a partial result before the sum has to be the one that computes it.
static const char * partial_error(const ggml_numa_tp_segment * segments, int i_sum, const ggml_tensor * part) {
    for (int i = i_sum; i >= 0; --i) {
        const ggml_cgraph * graph = segments[i].graph;
        for (int j = i == i_sum ? -1 : graph->n_nodes - 1; j >= 0; --j) {
            const ggml_tensor * node = graph->nodes[j];
            switch (node->op) {
                case GGML_OP_NONE: case GGML_OP_VIEW: case GGML_OP_RESHAPE: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE:
                case GGML_OP_FAKE_CPY:
                    continue;
                case GGML_OP_REDUCE:
                    if (!ggml_numa_tp_is_reduce(node) || (!overlaps(node->src[0], part) && !overlaps(node->src[1], part))) continue;
                    break;
                default:
                    if (!node->data || !overlaps(node, part)) continue;
            }
            const ggml_tensor * root = root_of(part);
            const bool same = root_of(node) == root || (node->op == GGML_OP_REDUCE && (root_of(node->src[0]) == root || root_of(node->src[1]) == root));
            return same ? nullptr : "a partial result is overwritten before the sum";
        }
        for (auto copy : segments[i].inputs) {
            if (copy && copy->data && overlaps(copy, part)) return "a partial result is overwritten by a copy before the sum";
        }
    }
    return "a partial result is never computed";
}

static bool is_no_op(const ggml_tensor * node) {
    return node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
           node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE;
}

namespace {
// A sum writes its result to the memory of both partial results. This lasts until something else is written there.
struct live_sum {
    const ggml_tensor * node;
    const char * begin[N_RANKS], * end[N_RANKS];
    bool intact[N_RANKS] = {true, true};

    explicit live_sum(const ggml_tensor * sum) : node(sum) {
        for (int r = 0; r < N_RANKS; ++r) {
            begin[r] = (const char *) sum->src[r]->data;
            end[r]   = begin[r] + ggml_nbytes(sum->src[r]);
        }
    }
};

// memory of a tensor, its size is computed when it is needed
struct extent {
    const ggml_tensor * t;
    size_t size = 0;
    bool overlaps(const char * begin, const char * end) {
        const char * data = (const char *) t->data;
        if (data >= end) return false;
        if (data >= begin) return true;
        if (size == 0) size = ggml_nbytes(t);
        return data + size > begin;
    }
};
}

// t is the sum, a partial result of it (which holds the sum by now) or a view of one of them
static bool names_sum(const ggml_tensor * t, const ggml_tensor * sum) {
    for (; t; t = t->view_src) {
        if (t == sum || t == sum->src[0] || t == sum->src[1]) return true;
    }
    return false;
}

// FAKE_CPY claims that dst already holds src: they share memory, or a sum has written the same result to both.
static bool fake_cpy_is_alias(const std::vector<live_sum> & sums, const ggml_tensor * node) {
    const ggml_tensor * dst = node->src[0], * src = node->src[1];
    if (!dst || !src || node->type != src->type || dst->type != src->type || ggml_nbytes(dst) != ggml_nbytes(src) || node->data != dst->data) return false;
    if (dst->data == src->data) return true;
    for (const auto & s : sums) {
        const void * a = s.node->src[0]->data, * b = s.node->src[1]->data;
        if (s.intact[0] && s.intact[1] && ((dst->data == a && src->data == b) || (dst->data == b && src->data == a))) return true;
    }
    return false;
}

bool ggml_numa_tp_validate(const ggml_numa_tp_segment * segments, int n_segments, bool allocated) {
    auto fail = [](const ggml_tensor * node, const char * why) {
        fprintf(stderr, "NUMA TP: cannot compute %s (%s): %s\n", node->name, ggml_op_name(node->op), why);
        return false;
    };
    std::vector<live_sum> sums; // few: the allocator soon uses their memory again
    auto written = [&sums](const ggml_tensor * t) {
        extent memory{t};
        for (size_t i = 0; i < sums.size();) {
            for (int r = 0; r < N_RANKS; ++r) sums[i].intact[r] = sums[i].intact[r] && !memory.overlaps(sums[i].begin[r], sums[i].end[r]);
            if (sums[i].intact[0] || sums[i].intact[1]) { ++i; continue; }
            sums[i] = sums.back();
            sums.pop_back();
        }
    };
    for (int i = 0; i < n_segments; ++i) {
        const ggml_cgraph * graph = segments[i].graph;
        if (auto node = ggml_numa_tp_find_unsupported(graph)) return fail(node, "it uses a partitioned tensor as a whole");
        for (auto copy : segments[i].inputs) if (allocated && copy && copy->data) written(copy);
        for (int j = 0; j < graph->n_nodes; ++j) {
            const ggml_tensor * node = graph->nodes[j];
            if (ggml_numa_tp_is_reduce(node)) {
                if (j > 0) return fail(node, "a sum has to be the first node of its split");
                if (auto why = reduce_error(node, allocated)) return fail(node, why);
                if (!allocated || ggml_is_empty(node)) continue;
                for (int r = 0; r < N_RANKS; ++r) {
                    if (auto why = partial_error(segments, i, node->src[r])) return fail(node, why);
                }
                for (int r = 0; r < N_RANKS; ++r) written(node->src[r]);
                sums.emplace_back(node);
                continue;
            }
            if (!allocated || is_no_op(node) || node->op == GGML_OP_REDUCE || ggml_is_empty(node)) continue;
            if (node->op == GGML_OP_FAKE_CPY) {
                if (!fake_cpy_is_alias(sums, node)) return fail(node, "its destination does not hold the source");
                continue;
            }
            // Whoever names the memory of a partial result by another tensor wants what was there before the sum.
            for (auto src : node->src) {
                if (!src || !src->data) continue;
                extent memory{src};
                for (const auto & s : sums) {
                    for (int r = 0; r < N_RANKS; ++r) {
                        if (s.intact[r] && memory.overlaps(s.begin[r], s.end[r]) && !names_sum(src, s.node)) {
                            return fail(node, "it needs a value that a sum has replaced");
                        }
                    }
                }
            }
            if (node->data) written(node);
        }
    }
    return true;
}

static const char * ROUTING_IDS          = "numa_tp_experts-";
static const char * ROUTING_COEFFICIENTS = "numa_tp_coefficients-";

void ggml_numa_tp_mark_routing(ggml_tensor * experts, ggml_tensor * coefficients, int il) {
    ggml_format_name(experts,      "%s%d", ROUTING_IDS, il);
    ggml_format_name(coefficients, "%s%d", ROUTING_COEFFICIENTS, il);
    for (ggml_tensor * t : { experts, coefficients }) {
        ggml_set_output(t);
        ggml_set_output(const_cast<ggml_tensor *>(root_of(t))); // the allocator looks at the owner of the memory
    }
}

// rows with a difference between two tensors of the same shape with 4-byte elements
static int64_t different_rows(const ggml_tensor * a, const ggml_tensor * b, int64_t & first, double & max_diff) {
    int64_t n = 0;
    first = -1;
    max_diff = 0;
    for (int64_t i2 = 0; i2 < a->ne[2]; ++i2) {
        for (int64_t i1 = 0; i1 < a->ne[1]; ++i1) {
            bool same = true;
            for (int64_t i0 = 0; i0 < a->ne[0]; ++i0) {
                const char * pa = (const char *) a->data + i2*a->nb[2] + i1*a->nb[1] + i0*a->nb[0];
                const char * pb = (const char *) b->data + i2*b->nb[2] + i1*b->nb[1] + i0*b->nb[0];
                if (!memcmp(pa, pb, 4)) continue;
                same = false;
                if (a->type == GGML_TYPE_F32) max_diff = std::max(max_diff, (double) std::fabs(*(const float *) pa - *(const float *) pb));
            }
            if (same) continue;
            if (n++ == 0) first = i2*a->ne[1] + i1;
        }
    }
    return n;
}

int ggml_numa_tp_check_routing(const ggml_numa_tp_segment * segments, int n_segments, ggml_numa_tp_stats & stats) {
    std::map<std::string, const ggml_tensor *> marked[N_RANKS];
    for (int i = 0; i < n_segments; ++i) {
        if (segments[i].rank != 0 && segments[i].rank != 1) continue;
        for (int j = 0; j < segments[i].graph->n_nodes; ++j) {
            const ggml_tensor * node = segments[i].graph->nodes[j];
            if (!strncmp(node->name, ROUTING_IDS, strlen(ROUTING_IDS)) || !strncmp(node->name, ROUTING_COEFFICIENTS, strlen(ROUTING_COEFFICIENTS))) {
                marked[segments[i].rank][node->name] = node;
            }
        }
    }
    int n_different = 0;
    auto missing = [&](const std::string & what) {
        ++n_different;
        if (++stats.routing_missing <= 10) fprintf(stderr, "NUMA TP: %s\n", what.c_str());
    };
    for (int r = 0; r < N_RANKS; ++r) {
        for (const auto & [name, t] : marked[r]) {
            if (!marked[1 - r].count(name)) missing(name + ": only rank " + std::to_string(r) + " has it");
        }
        if (stats.routing_expected >= 0 && (int) marked[r].size() != stats.routing_expected) {
            missing("rank " + std::to_string(r) + " has " + std::to_string(marked[r].size()) + " routing tensors instead of " + std::to_string(stats.routing_expected));
        }
    }
    for (const auto & [name, a] : marked[0]) {
        const auto it = marked[1].find(name);
        if (it == marked[1].end()) continue;
        const ggml_tensor * b = it->second;
        ++stats.routing_checked;
        int64_t first = -1, n = -1;
        double max_diff = 0;
        if (a->type == b->type && (a->type == GGML_TYPE_I32 || a->type == GGML_TYPE_F32) && ggml_are_same_shape(a, b)) {
            n = different_rows(a, b, first, max_diff);
        }
        if (n == 0) continue;
        ++n_different;
        if (++stats.routing_different > 10) continue;
        if (n < 0) {
            fprintf(stderr, "NUMA TP: %s: the ranks use different types or shapes\n", name.c_str());
        } else {
            fprintf(stderr, "NUMA TP: %s: %lld rows differ between the ranks, the first is %lld, largest difference %g\n",
                    name.c_str(), (long long) n, (long long) first, max_diff);
        }
    }
    return n_different;
}

GGML_CALL static ggml_status rank_backend_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto ctx  = (rank_backend_context *) backend->context;
    auto self = rank_team::current();
    if (self) {
        return compute_on_team(ctx, self, graph);
    }
    // Called from outside the executor (evaluation callbacks, single-backend graphs): one rank at a time
    std::lock_guard<std::mutex> lock(ctx->teams->run_mutex);
    auto team = ctx->teams->team[ctx->rank].get();
    ggml_status status = GGML_STATUS_SUCCESS;
    std::function<void()> job = [&] {
        if (graph->n_nodes > 0 && ggml_numa_tp_is_reduce(graph->nodes[0])) {
            if (const char * why = reduce_error(graph->nodes[0], true)) {
                fprintf(stderr, "NUMA TP: cannot compute %s: %s\n", graph->nodes[0]->name, why);
                status = GGML_STATUS_FAILED;
                return;
            }
            sum_range(graph->nodes[0], 0, ggml_nelements(graph->nodes[0]));
        }
        status = compute_on_team(ctx, team, graph);
    };
    if (!team->coordinator) {
        rank_team::caller_scope scope(*team);
        return team->run(job) ? status : GGML_STATUS_FAILED;
    }
    team->submit(std::move(job));
    return team->wait() ? status : GGML_STATUS_FAILED;
}

GGML_CALL static bool rank_backend_supports_op(ggml_backend_t, const ggml_tensor *) { return true; }
GGML_CALL static bool rank_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_numa_rank(buft) == ((rank_backend_context *) backend->context)->rank;
}
GGML_CALL static bool rank_backend_offload_op(ggml_backend_t, const ggml_tensor *) { return false; }

static ggml_guid_t rank_backend_guid() {
    static ggml_guid guid = { 0x4e, 0x55, 0x4d, 0x41, 0x2d, 0x54, 0x50, 0x2d, 0x72, 0x61, 0x6e, 0x6b, 0x00, 0x00, 0x00, 0x01 };
    return &guid;
}

ggml_backend_t ggml_backend_numa_rank_init(int rank) {
    if (!ggml_numa_tp_active() || rank < 0 || rank >= N_RANKS) return nullptr;
    std::unique_ptr<rank_backend_context> ctx(new rank_backend_context);
    ctx->rank  = rank;
    ctx->name  = "NUMA" + std::to_string(rank);
    try {
        ctx->teams = get_teams();
    } catch (const std::exception & e) { // no thread for a coordinator
        fprintf(stderr, "NUMA TP: cannot start the worker teams: %s\n", e.what());
        return nullptr;
    }
    ggml_backend_i iface = {};
    iface.get_name                = rank_backend_name;
    iface.free                    = rank_backend_free;
    iface.get_default_buffer_type = rank_backend_buft;
    iface.graph_compute           = rank_backend_compute;
    iface.supports_op             = rank_backend_supports_op;
    iface.supports_buft           = rank_backend_supports_buft;
    iface.offload_op              = rank_backend_offload_op;
    return new ggml_backend { rank_backend_guid(), iface, ctx.release() };
}

bool ggml_backend_is_numa_rank(ggml_backend_t backend) {
    return backend && ggml_guid_matches(backend->guid, rank_backend_guid());
}
int ggml_backend_numa_rank(ggml_backend_t backend) {
    return ggml_backend_is_numa_rank(backend) ? ((rank_backend_context *) backend->context)->rank : -1;
}
void ggml_backend_numa_rank_set_n_threads(ggml_backend_t backend, int n_threads) {
    GGML_ASSERT(ggml_backend_is_numa_rank(backend) && n_threads > 0);
    ((rank_backend_context *) backend->context)->n_threads = n_threads;
}
void ggml_backend_numa_rank_set_abort_callback(ggml_backend_t backend, ggml_abort_callback cb, void * data) {
    GGML_ASSERT(ggml_backend_is_numa_rank(backend));
    auto ctx = (rank_backend_context *) backend->context;
    ctx->abort_callback      = cb;
    ctx->abort_callback_data = data;
}

// -------------------------------------------------------------------------------------------------- executor

bool ggml_numa_tp_run(ggml_backend_t rank0, ggml_backend_t rank1, const std::function<void(int)> & fn) {
    ggml_backend_t backend[N_RANKS] = { rank0, rank1 };
    auto teams = ((rank_backend_context *) rank0->context)->teams;
    GGML_ASSERT(!rank_team::current() && "nested ggml_numa_tp_run");
    std::lock_guard<std::mutex> lock(teams->run_mutex);
    // Both jobs exist before the first one starts: a rank that runs alone would wait for the other one forever.
    std::function<void()> jobs[N_RANKS];
    for (int r = 0; r < N_RANKS; ++r) {
        jobs[r] = [&, r] {
            try {
                rank_team::current()->set_size(((rank_backend_context *) backend[r]->context)->n_threads);
                if (ggml_numa_tp_stats_enabled()) {
                    auto & stats = ggml_numa_tp_stats_get(backend[0]);
                    stats.n_threads[r] = rank_team::current()->started;
                    stats.region_us[r] = rank_team::current()->region_us;
                    rank_team::current()->costs = {};
                }
                fn(r);
            } catch (...) {
                teams->broken.store(true, std::memory_order_release); // lets the other rank out of ggml_numa_tp_sync
                throw;
            }
        };
    }
    for (int r = 0; r < N_RANKS; ++r) {
        teams->arrived[r].value.store(0, std::memory_order_relaxed);
        teams->failed[r].value.store(UINT64_MAX, std::memory_order_relaxed);
    }
    teams->broken.store(false, std::memory_order_relaxed);
    auto * profile = ggml_numa_tp_stats_get(rank0).profile;
    // The caller moves to its CPU before it wakes a coordinator: it may be on the CPU of that one.
    std::optional<rank_team::caller_scope> scope;
    if (!teams->team[0]->coordinator) scope.emplace(*teams->team[0]);
    for (int r = 0; r < N_RANKS; ++r) {
        if (profile) profile->submitted[r] = ggml_time_ns(); // the job may start before submit() returns
        if (teams->team[r]->coordinator) teams->team[r]->submit(std::move(jobs[r]));
    }
    // Always wait for both: the jobs use this frame and the buffers of the graph.
    bool ok = !scope || teams->team[0]->run(jobs[0]);
    for (auto & team : teams->team) ok = (!team->coordinator || team->wait()) && ok;
    return ok;
}

bool ggml_numa_tp_copy(ggml_backend_t rank0, ggml_backend_t rank1, const std::vector<ggml_host_copy_range> (&copies)[N_RANKS]) {
    size_t total[N_RANKS] = {0, 0};
    for (int r = 0; r < N_RANKS; ++r) for (const auto & c : copies[r]) total[r] += c.bytes;
    if (total[0] + total[1] < (256u << 10)) { // less work than waking the teams
        for (const auto & list : copies) for (const auto & c : list) memcpy(c.dst, c.src, c.bytes);
        return true;
    }
    return ggml_numa_tp_run(rank0, rank1, [&](int r) {
        rank_team * team = rank_team::current();
        team->parallel(team->size, [&](int ith, int nth) {
            // the lists are cut by bytes, so one long copy is shared too
            const size_t begin = total[r]*ith/nth/ALIGN*ALIGN, end = ith == nth - 1 ? total[r] : total[r]*(ith + 1)/nth/ALIGN*ALIGN;
            size_t at = 0;
            for (const auto & c : copies[r]) {
                const size_t lo = std::max(at, begin), hi = std::min(at + c.bytes, end);
                if (lo < hi) memcpy((char *) c.dst + (lo - at), (const char *) c.src + (lo - at), hi - lo);
                at += c.bytes;
            }
        });
    });
}

// Until a rank has reached ticket t. False if it will not: all workers that wait for the same ticket get the same answer.
static bool wait_for_rank(const ggml_numa_tp_teams & teams, const rank_team & self, int rank, uint64_t t) {
    const auto & arrived = teams.arrived[rank].value;
    bool here = true;
    self.wait_until([&] {
        if (arrived.load(std::memory_order_acquire) >= t) return true;
        if (!teams.broken.load(std::memory_order_acquire)) return false;
        here = arrived.load(std::memory_order_acquire) >= t; // it may have arrived just before it left
        return true;
    });
    return here;
}

bool ggml_numa_tp_sync(int rank) {
    rank_team * self = rank_team::current();
    GGML_ASSERT(self && self->rank == rank);
    ggml_numa_tp_teams & teams = *self->teams;
    const uint64_t t = teams.arrived[rank].value.load(std::memory_order_relaxed) + 1;
    teams.arrived[rank].value.store(t, std::memory_order_release);
    return wait_for_rank(teams, *self, 1 - rank, t);
}

bool ggml_numa_tp_worker::sync() {
    ++ticket;
    if (ith == 0) {
        auto & failed = teams->failed[rank].value;
        if (!ok && failed.load(std::memory_order_relaxed) == UINT64_MAX) failed.store(ticket, std::memory_order_relaxed);
        teams->arrived[rank].value.store(ticket, std::memory_order_release);
    } else { // worker 0 always comes: when it leaves, all workers leave at the same point
        teams->team[rank]->wait_until([&] { return teams->arrived[rank].value.load(std::memory_order_acquire) >= ticket; });
    }
    if (!wait_for_rank(*teams, *teams->team[rank], 1 - rank, ticket)) return false;
    // compared with the ticket, because the other rank may have gone on and failed since then
    if (teams->failed[1 - rank].value.load(std::memory_order_relaxed) <= ticket) ok = false;
    return true;
}

bool ggml_numa_tp_worker::leader(const std::function<void()> & fn) {
    rank_team & team = *teams->team[rank];
    if (nth == 1) {
        fn();
        return true;
    }
    if (ith > 0) return team.help(ith, n_posts) == nullptr;
    try {
        fn();
    } catch (...) {
        team.error = std::current_exception();
    }
    team.post(nullptr, team.error ? &team.error : nullptr);
    return !team.error;
}

ggml_status ggml_numa_tp_worker::compute(ggml_numa_tp_prepared * segment) {
    if (segment->nodes.empty()) return GGML_STATUS_SUCCESS;
    if (segment->cplan.n_threads > 1) return ggml_graph_run_compute(segment->state(), ith);
    if (ith == 0) segment->status = ggml_graph_run_compute(segment->state(), 0);
#ifdef GGML_USE_OPENMP
    #pragma omp barrier
#endif
    return segment->status;
}

bool ggml_numa_tp_shares_team() {
    static const bool on = env_int("GGML_NUMA_TP_TEAM", 1) != 0;
    const rank_team * team = rank_team::current();
    bool fixed = false; // OpenMP starts the same number of threads every time
#ifdef GGML_USE_OPENMP
    fixed = !omp_get_dynamic();
#endif
    return on && fixed && team->size > 1 && team->started == team->size;
}

void ggml_numa_tp_walk(bool shared_team, const std::function<void(ggml_numa_tp_worker &)> & fn) {
    rank_team * team = rank_team::current();
    GGML_ASSERT(team && team->region == 0);
    if (!shared_team) {
        ggml_numa_tp_worker worker = {team->rank, 0, 1, team->teams};
        fn(worker);
        return;
    }
    const bool timed = ggml_numa_tp_stats_enabled(), profiled = ggml_compute_profile_on();
    const int64_t t_start = timed || profiled ? ggml_time_ns() : 0;
    int64_t t_end = 0;
    std::atomic<int64_t> t_last{0}; // start of the last worker
    team->open_shared_region();
    team->start_region(team->size, [&](int ith, int nth) {
        GGML_ASSERT(nth == team->size);
        if (timed) {
            const int64_t t = ggml_time_ns();
            for (int64_t last = t_last.load(std::memory_order_relaxed); last < t && !t_last.compare_exchange_weak(last, t, std::memory_order_relaxed);) {}
        }
        if (ith == 0 && profiled) ggml_compute_profile_add(GGML_TIME_ENTER, t_start);
        ggml_numa_tp_worker worker = {team->rank, ith, nth, team->teams};
        fn(worker);
        if (ith == 0 && profiled) t_end = ggml_time_ns();
    });
    team->region = 0;
    if (profiled) ggml_compute_profile_add(GGML_TIME_EXIT, t_end);
    if (timed) {
        team->costs.regions++;
        team->costs.late_us += (t_last - t_start)/1000;
    }
    if (team->error) std::rethrow_exception(std::exchange(team->error, nullptr));
}

namespace {
// Each rank sums one half, in whole cache lines, and writes the sum to both operands.
struct reduce_part {
    static constexpr int64_t line = ALIGN / sizeof(float);
    int64_t i0, i1;
    reduce_part(int rank, const ggml_tensor * node) {
        const int64_t n = ggml_nelements(node), half = n / 2 / line * line;
        i0 = rank == 0 ? 0 : half;
        i1 = rank == 0 ? half : n;
    }
    bool one_thread(int nth) const { return std::min<int64_t>(nth, (i1 - i0) / 4096) <= 1; }
    void sum(ggml_tensor * node, int ith, int nth) const {
        const int64_t lines = (i1 - i0 + line - 1) / line;
        const int64_t a = i0 + lines * ith / nth * line, b = std::min(i1, i0 + lines * (ith + 1) / nth * line);
        if (a < b) sum_range(node, a, b);
    }
};
}

void ggml_numa_tp_reduce(int rank, ggml_tensor * node) {
    rank_team * team = rank_team::current();
    GGML_ASSERT(team && team->rank == rank);
    const reduce_part part(rank, node);
    if (part.one_thread(team->size)) return part.sum(node, 0, 1);
    // same team size as the graphs: another size would restart the OpenMP workers
    team->parallel(team->size, [&](int ith, int nth) { part.sum(node, ith, nth); });
}

void ggml_numa_tp_worker::reduce(ggml_tensor * node) {
    if (nth == 1) return ggml_numa_tp_reduce(rank, node);
    const reduce_part part(rank, node);
    if (part.one_thread(nth)) { // the sync waits for worker 0
        if (ith == 0) part.sum(node, 0, 1);
        return;
    }
    part.sum(node, ith, nth);
#ifdef GGML_USE_OPENMP
    #pragma omp barrier
#endif
}

#endif
