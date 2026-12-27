#include "llama-decode-stats.h"

#include "ggml.h"
#include "ggml-numa-tp.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static int env_int(const char * name) { const char * v = getenv(name); return v ? atoi(v) : 0; }

std::unique_ptr<llama_decode_stats> llama_decode_stats::create() {
    const int profile = env_int("LLAMA_DECODE_PROFILE");
    if (!profile && !env_int("LLAMA_DECODE_STATS") && !env_int("GGML_NUMA_TP_STATS")) return nullptr;
    auto stats = std::make_unique<llama_decode_stats>();
    stats->profile = profile;
    return stats;
}

void llama_decode_stats::enter() {
    t_last = ggml_time_us();
    t_before = *last_end ? t_last - *last_end : 0;
    if (t_before > 100000) {
        idle_us += t_before;
        t_before = 0;
    }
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
    if (!cur) return;
    cur->builds++;
    cur->width_builds[cur_width]++;
}

void llama_decode_stats::leave() {
    cur = nullptr;
    *last_end = ggml_time_us();
}

void llama_decode_stats::reset() {
    for (auto & c : phase) c = {};
    saves = save_us = restores = restore_us = idle_us = 0;
    *last_end = ggml_time_us();
}

// ------------------------------------------------------------------------------------------ time inside the graphs

llama_op_family llama_family_of(const ggml_tensor * node) {
    auto has = [](const char * name, std::initializer_list<const char *> parts) {
        return std::any_of(parts.begin(), parts.end(), [&](const char * p) { return strstr(name, p) != nullptr; });
    };
    const char * name = node->name;
    switch (node->op) {
        case GGML_OP_MOE_FUSED_UP_GATE: return LLAMA_FAMILY_EXPERTS_UP;
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_ROPE:              return LLAMA_FAMILY_ATTN;
        case GGML_OP_DELTA_NET:         return LLAMA_FAMILY_DELTA_NET;
        case GGML_OP_L2_NORM:
        case GGML_OP_SSM_CONV:          return LLAMA_FAMILY_RECURRENT;
        case GGML_OP_FUSED_UP_GATE:     return LLAMA_FAMILY_FFN_UP;
        case GGML_OP_RMS_NORM:
        case GGML_OP_FUSED_RMS_NORM:
        case GGML_OP_NORM:              return LLAMA_FAMILY_NORM;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID: {
            const char * w = node->src[0]->name;
            if (has(w, {"eh_proj"}))                                 return LLAMA_FAMILY_MTP_IN;
            if (has(w, {"gate_inp"}))                                return LLAMA_FAMILY_ROUTING;
            if (has(w, {"down_exps"}))                               return LLAMA_FAMILY_EXPERTS_DOWN;
            if (has(w, {"up_exps", "gate_exps", "up_gate_exps"}))    return LLAMA_FAMILY_EXPERTS_UP;
            if (has(w, {"ffn_down"}))                                return LLAMA_FAMILY_FFN_DOWN;
            if (has(w, {"ffn_up", "ffn_gate"}))                      return LLAMA_FAMILY_FFN_UP;
            if (has(w, {"attn_output", "ssm_out"}))                  return LLAMA_FAMILY_ATTN_OUT;
            if (has(w, {"attn_q", "attn_k", "attn_v", "attn_gate"})) return LLAMA_FAMILY_ATTN_IN;
            if (has(w, {"ssm_"}))                                    return LLAMA_FAMILY_RECURRENT;
            if (has(w, {"output", "token_embd"}) || has(name, {"result_output"})) return LLAMA_FAMILY_OUTPUT;
            break;
        }
        default: break;
    }
    if (has(name, {"ffn_moe_logits", "ffn_moe_probs", "ffn_moe_argsort", "ffn_moe_topk", "ffn_moe_weights", "gate_inp"})) return LLAMA_FAMILY_ROUTING;
    if (has(name, {"ffn_moe_"}))                                                   return LLAMA_FAMILY_EXPERTS_SUM;
    if (has(name, {"mtp_concat"}))                                                 return LLAMA_FAMILY_MTP_IN;
    if (has(name, {"inp_embd"}))                                                   return LLAMA_FAMILY_INPUT;
    if (has(name, {"cache_k", "cache_v", "k_cache", "v_cache"}))                   return LLAMA_FAMILY_ATTN;
    if (has(name, {"conv", "state", "alpha", "beta", "softplus", "delta", "linear_attn", "cache_s"})) return LLAMA_FAMILY_RECURRENT;
    return LLAMA_FAMILY_OTHER;
}

// operation, name without the numbers of layer and rank, type of the weights
static std::string node_key(const ggml_tensor * node) {
    std::string name = node->name;
    switch (node->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_FUSED_UP_GATE:
        case GGML_OP_MOE_FUSED_UP_GATE: {
            const auto * w = node->src[0];
            name = w->name;
            if (const size_t end = name.find(".weight"); end != std::string::npos) name.resize(end);
            if (const size_t dot = name.find('.', 4); name.rfind("blk.", 0) == 0 && dot != std::string::npos) name.erase(0, dot + 1);
            name += std::string(" ") + ggml_type_name(w->type) + " " + std::to_string(w->ne[0]) + "x" + std::to_string(w->ne[1]);
            break;
        }
        default:
            // "name-<layer>", "node_<number>", "cache_k_l3.0 (view) (copy of ...)"
            name.resize(std::min(name.size(), name.find_first_of(" (")));
            while (!name.empty() && (isdigit((unsigned char) name.back()) || name.back() == '-' || name.back() == '.')) name.pop_back();
    }
    return std::string(ggml_op_name(node->op)) + " " + (name.empty() ? "-" : name);
}

static int family_of(const ggml_node_time & e) {
    if (e.node) return llama_family_of(e.node);
    if (e.kind == GGML_TIME_ENTER) return LLAMA_FAMILY_ENTER;
    if (e.kind == GGML_TIME_EXIT)  return LLAMA_FAMILY_EXIT;
#ifdef GGML_NUMA_SHARD
    switch (e.kind) {
        case ggml_numa_tp_profile::SUM:  return LLAMA_FAMILY_SUM;
        case ggml_numa_tp_profile::COPY: return LLAMA_FAMILY_COPY;
        case ggml_numa_tp_profile::SYNC: return LLAMA_FAMILY_SYNC;
        case ggml_numa_tp_profile::PLAN: return LLAMA_FAMILY_PLAN;
        case ggml_numa_tp_profile::SUBMIT: return LLAMA_FAMILY_SUBMIT;
        case ggml_numa_tp_profile::WAKE: return LLAMA_FAMILY_WAKE;
        case ggml_numa_tp_profile::FINISH: return LLAMA_FAMILY_FINISH;
        default: break;
    }
#endif
    return LLAMA_FAMILY_DISPATCH;
}

void llama_decode_stats::add(const ggml_node_time * path, size_t n, int64_t wall_ns, const ggml_numa_tp_profile * ranks) {
    auto & c = *cur;
    int64_t rest = wall_ns;
    auto add_to = [](op_time & t, const ggml_node_time & e) {
        t.n++;
        t.macs    += e.macs;
        t.prep_ns += e.prep_ns;
        t.work_ns += e.work_ns;
        t.wait_ns += e.wait_ns;
    };
    for (size_t i = 0; i < n; ++i) {
        const auto & e = path[i];
        rest -= e.work_ns + e.wait_ns;
        const int family = family_of(e);
        auto & f = c.family[family];
        add_to(f, e);
        c.width_ns[cur_width][family] += e.work_ns + e.wait_ns;
        if (ranks) f.macs -= e.macs; // counted below, for both ranks
        if (profile > 1 && e.node) add_to(c.nodes[node_key(e.node)], e);
    }
    c.graph_ns += wall_ns;
    c.family[LLAMA_FAMILY_DISPATCH].work_ns += rest;
    c.width_ns[cur_width][LLAMA_FAMILY_DISPATCH] += rest;
#ifdef GGML_NUMA_SHARD
    if (ranks) {
        for (int r = 0; r < GGML_NUMA_TP_RANKS; ++r) {
            c.rank_wait_ns[r] += ranks->wait_ns[r];
            for (int i = 0; i < ranks->n[r]; ++i) {
                const auto & e = ranks->rank[r][i];
                auto & f = c.family[family_of(e)];
                f.macs       += e.macs;
                f.rank_ns[r] += e.work_ns + e.wait_ns;
                if (profile > 1 && e.node) c.nodes[node_key(e.node)].rank_ns[r] += e.work_ns + e.wait_ns;
            }
        }
    }
#endif
}

llama_decode_stats::recording::recording(llama_decode_stats * s, ggml_numa_tp_stats * tp)
    : stats(s && s->profile && s->cur ? s : nullptr), tp(tp) {
    if (!stats) return;
#ifdef GGML_NUMA_SHARD
    if (tp) {
        if (!stats->tp_profile) stats->tp_profile = std::make_shared<ggml_numa_tp_profile>();
        stats->tp_profile->path.clear();
        tp->profile = stats->tp_profile.get();
    }
#endif
    if (!tp) {
        if (stats->nodes.empty()) stats->nodes.resize(65536);
        entries = {stats->nodes.data(), 0, (int) stats->nodes.size(), 0, 0};
        ggml_set_compute_profile(&entries);
    }
    t_start = ggml_time_ns();
}

llama_decode_stats::recording::~recording() {
    if (!stats) return;
    const int64_t wall_ns = ggml_time_ns() - t_start;
    if (!tp) ggml_set_compute_profile(nullptr);
    stats->lap(COMPUTE);
#ifdef GGML_NUMA_SHARD
    if (tp) {
        tp->profile = nullptr;
        stats->add(stats->tp_profile->path.data(), stats->tp_profile->path.size(), wall_ns, stats->tp_profile.get());
        stats->lap(PROFILE);
        return;
    }
#endif
    stats->add(stats->nodes.data(), entries.n, wall_ns, nullptr);
    stats->lap(PROFILE);
}

// ---------------------------------------------------------------------------------------------------------- printing

static const char * phase_names[LLAMA_PHASE_COUNT] = { "prefill", "decode", "verification", "replay", "MTP_warmup", "MTP_update", "MTP_draft" };
static const char * family_names[LLAMA_FAMILY_COUNT] = {
    "embeddings", "mtp_in", "attn_in", "attn_out", "attention", "delta_net", "recurrent", "moe_routing", "experts_up", "experts_down",
    "experts_sum", "ffn_up", "ffn_down", "norm", "output", "elementwise", "tp_reduce", "tp_copy", "tp_sync", "tp_plan", "tp_submit",
    "tp_wake", "tp_finish", "region_enter", "region_exit", "dispatch" };

void llama_decode_stats::print_profile(const char * name, const counters & c) const {
    if (!c.graph_ns) return;
    const double ms = 1e6*c.evals;
    int64_t sum = 0;
    for (const auto & t : c.family) sum += t.work_ns + t.wait_ns;
    fprintf(stderr, "DECODE PROFILE: %-12s graph_ms %.3f sum_ms %.3f per eval, ranks wait %.3f %.3f\n", name,
            c.graph_ns/ms, sum/ms, c.rank_wait_ns[0]/ms, c.rank_wait_ns[1]/ms);
    auto line = [&](const char * what, const char * key, const op_time & t) {
        fprintf(stderr, "DECODE PROFILE: %-12s %s %s n %.1f ms %.4f prep %.4f wait %.4f gmac %.4f rank0 %.4f rank1 %.4f\n", name, what, key,
                (double) t.n/c.evals, (t.work_ns + t.wait_ns)/ms, t.prep_ns/ms, t.wait_ns/ms, t.macs/1e9/c.evals, t.rank_ns[0]/ms, t.rank_ns[1]/ms);
    };
    for (int f = 0; f < LLAMA_FAMILY_COUNT; ++f) {
        const auto & t = c.family[f];
        if (t.n || t.work_ns || t.rank_ns[0] || t.rank_ns[1]) line("family", family_names[f], t);
    }
    if (&c == &phase[LLAMA_PHASE_VERIFY]) {
        for (int w = 1; w < 9; ++w) {
            if (!c.width[w]) continue;
            int64_t total = 0;
            for (auto ns : c.width_ns[w]) total += ns;
            fprintf(stderr, "DECODE WIDTH: %-12s %d tokens, evals %lld, ms per eval: graph %.3f |", name, w, (long long) c.width[w], total/1e6/c.width[w]);
            for (int f = 0; f < LLAMA_FAMILY_COUNT; ++f) if (c.width_ns[w][f]) fprintf(stderr, " %s %.4f", family_names[f], c.width_ns[w][f]/1e6/c.width[w]);
            fprintf(stderr, "\n");
        }
    }
    for (const auto & [key, t] : c.nodes) line("node", ("\"" + key + "\"").c_str(), t);
}

void llama_decode_stats::print() {
    static const char * parts[N_PARTS] = { "before", "prepare", "build", "alloc", "inputs", "compute", "profile", "logits", "hidden" };
    for (int i = 0; i < LLAMA_PHASE_COUNT; ++i) {
        const auto & c = phase[i];
        if (!c.evals) continue;
        int64_t total = 0;
        for (auto us : c.us) total += us;
        fprintf(stderr, "DECODE STATS: %-12s evals %lld tokens %lld outputs %lld built %lld total_ms %.1f | ms per eval:", phase_names[i],
                (long long) c.evals, (long long) c.tokens, (long long) c.outputs, (long long) c.builds, total/1000.0);
        for (int p = 0; p < N_PARTS; ++p) fprintf(stderr, " %s %.3f", parts[p], c.us[p]/1000.0/c.evals);
        fprintf(stderr, "\n");
        if (c.tokens != c.evals) {
            fprintf(stderr, "DECODE STATS: %-12s evals(built) by number of tokens:", phase_names[i]);
            for (int w = 1; w < 9; ++w) if (c.width[w]) fprintf(stderr, " %d: %lld(%lld)", w, (long long) c.width[w], (long long) c.width_builds[w]);
            if (c.width[0]) fprintf(stderr, " more: %lld(%lld)", (long long) c.width[0], (long long) c.width_builds[0]);
            fprintf(stderr, "\n");
        }
        print_profile(phase_names[i], c);
    }
    if (saves || restores) {
        fprintf(stderr, "DECODE STATS: checkpoints  saved %lld, %.3f ms each; restored %lld, %.3f ms each (inside `before`)\n",
                (long long) saves, saves ? save_us/1000.0/saves : 0.0, (long long) restores, restores ? restore_us/1000.0/restores : 0.0);
    }
    if (idle_us) fprintf(stderr, "DECODE STATS: idle         %.1f ms in pauses of more than 100 ms\n", idle_us/1000.0);
    reset();
}
