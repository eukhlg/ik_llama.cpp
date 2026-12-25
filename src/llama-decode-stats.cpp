#include "llama-decode-stats.h"

#include "ggml.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>

static std::atomic<int64_t> g_last_end{0}; // of any context: the target and the MTP layer take turns

std::unique_ptr<llama_decode_stats> llama_decode_stats::create() {
    auto on = [](const char * name) { const char * v = getenv(name); return v && atoi(v) != 0; };
    if (!on("LLAMA_DECODE_STATS") && !on("GGML_NUMA_TP_STATS")) return nullptr;
    return std::make_unique<llama_decode_stats>();
}

void llama_decode_stats::enter() {
    t_last = ggml_time_us();
    const int64_t end = g_last_end.load(std::memory_order_relaxed);
    t_before = end && t_last - end < 100000 ? t_last - end : 0; // longer: the server was idle
}

void llama_decode_stats::begin(llama_decode_phase p, int n_tokens, int n_outputs) {
    cur = &phase[p];
    cur_width = n_tokens >= 1 && n_tokens <= 8 ? n_tokens : 0;
    cur->evals++;
    cur->tokens  += n_tokens;
    cur->outputs += n_outputs;
    cur->width[cur_width]++;
    cur->us[BEFORE] += t_before;
    t_before = 0;
    lap(PREPARE);
}

void llama_decode_stats::lap(part p) {
    if (!cur) return;
    const int64_t t = ggml_time_us();
    cur->us[p] += t - t_last;
    t_last = t;
}

void llama_decode_stats::built() {
    cur->builds++;
    cur->width_builds[cur_width]++;
}

void llama_decode_stats::leave() {
    cur = nullptr;
    g_last_end.store(ggml_time_us(), std::memory_order_relaxed);
}

void llama_decode_stats::print() {
    static const char * names[LLAMA_PHASE_COUNT] = { "prefill", "decode", "verification", "replay", "MTP_warmup", "MTP_update", "MTP_draft" };
    static const char * parts[N_PARTS] = { "before", "prepare", "build", "alloc", "inputs", "compute", "logits", "hidden" };
    for (int i = 0; i < LLAMA_PHASE_COUNT; ++i) {
        const auto & c = phase[i];
        if (!c.evals) continue;
        int64_t total = 0;
        for (auto us : c.us) total += us;
        fprintf(stderr, "DECODE STATS: %-12s evals %lld tokens %lld outputs %lld built %lld total_ms %.1f | ms per eval:", names[i],
                (long long) c.evals, (long long) c.tokens, (long long) c.outputs, (long long) c.builds, total/1000.0);
        for (int p = 0; p < N_PARTS; ++p) fprintf(stderr, " %s %.3f", parts[p], c.us[p]/1000.0/c.evals);
        fprintf(stderr, "\n");
        if (c.tokens == c.evals) continue;
        fprintf(stderr, "DECODE STATS: %-12s evals(built) by number of tokens:", names[i]);
        for (int w = 1; w < 9; ++w) if (c.width[w]) fprintf(stderr, " %d: %lld(%lld)", w, (long long) c.width[w], (long long) c.width_builds[w]);
        if (c.width[0]) fprintf(stderr, " more: %lld(%lld)", (long long) c.width[0], (long long) c.width_builds[0]);
        fprintf(stderr, "\n");
    }
    if (saves || restores) {
        fprintf(stderr, "DECODE STATS: checkpoints  saved %lld, %.3f ms each; restored %lld, %.3f ms each (inside `before`)\n",
                (long long) saves, saves ? save_us/1000.0/saves : 0.0, (long long) restores, restores ? restore_us/1000.0/restores : 0.0);
    }
    *this = llama_decode_stats();
}
