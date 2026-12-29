#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

#include "llama-context.h"
#include "llama-decode-stats.h"
#include "ggml-barrier-stats.h"

static int env_int(const char * name) { const char * v = getenv(name); return v ? atoi(v) : 0; }

std::unique_ptr<llama_decode_stats> llama_decode_stats::create() {
    const int profile = env_int("LLAMA_DECODE_PROFILE");
    if (!profile && !env_int("LLAMA_DECODE_STATS")) return nullptr;
    auto stats = std::make_unique<llama_decode_stats>();
    stats->profile = profile;
    stats->print_zero = env_int("LLAMA_DECODE_ZERO") != 0;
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

static llama_decode_phase phase_of(const llama_context & ctx, int n_tokens, bool replay) {
    switch (ctx.cparams.mtp_op_type) {
        case MTP_OP_WARMUP:          return LLAMA_PHASE_MTP_WARMUP;
        case MTP_OP_UPDATE_ACCEPTED: return LLAMA_PHASE_MTP_UPDATE;
        case MTP_OP_DRAFT_GEN:       return LLAMA_PHASE_MTP_DRAFT;
        default: break;
    }
    if (replay) return LLAMA_PHASE_REPLAY;
    if (n_tokens == 1) return LLAMA_PHASE_DECODE;
    // the server also asks for every output of a prompt when MTP is on, so look at the length too
    return (int) ctx.n_outputs == n_tokens && n_tokens <= 16 ? LLAMA_PHASE_VERIFY : LLAMA_PHASE_PREFILL;
}

void llama_decode_stats::begin(const llama_context & ctx, int n_tokens, bool last) {
    const auto p = phase_of(ctx, n_tokens, replay);
    if (last) replay = false;
    if (ctx.cparams.warmup) return;
    cur = &phase[p];
    cur_width = n_tokens >= 1 && n_tokens <= 8 ? n_tokens : 0;
    cur->evals++;
    cur->tokens  += n_tokens;
    cur->outputs += ctx.n_outputs;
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
    saves = save_ns = restores = restore_ns = restore_laps = restore_bytes = idle_us = 0;
    for (auto & ns : restore_part_ns) ns = 0;
    for (auto & n  : sampling_n)      n  = 0;
    for (auto & ns : sampling_ns)     ns = 0;
    *last_end = ggml_time_us();
}

// ------------------------------------------------------------------------------------------ time inside the graphs

static llama_op_family llama_family_of(const ggml_tensor * node) {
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

static llama_op_family family_of(const ggml_node_time & e) {
    switch (e.kind) {
        case GGML_TIME_REDUCE: return LLAMA_FAMILY_REDUCE;
        case GGML_TIME_COPY:   return LLAMA_FAMILY_COPY;
        case GGML_TIME_SYNC:   return LLAMA_FAMILY_SYNC;
        case GGML_TIME_ENTER:  return LLAMA_FAMILY_ENTER;
        case GGML_TIME_EXIT:   return LLAMA_FAMILY_EXIT;
        default:               return llama_family_of(e.node);
    }
}

// Calls f(entry) for everything that decided how long the graph took, from the end to the start. A rank that waits at a
// meeting point does not decide anything: the path continues with the one that arrives last.
template <typename F> static void critical_path(int n_teams, int64_t t_start, int64_t t_end, F && f) {
    struct team { const ggml_node_time * entries; int i; std::vector<int> syncs; };
    std::vector<team> teams;
    for (int k = 0; k < n_teams; ++k) {
        const auto * t = ggml_instr_record_team(k);
        if (t->n == 0) continue;
        teams.push_back({t->entries, t->n, {}});
        for (int i = 0; i < t->n; ++i) if (t->entries[i].kind == GGML_TIME_SYNC) teams.back().syncs.push_back(i);
    }
    if (teams.empty()) return;
    // the ranks meet equally often, unless one has failed
    for (const auto & t : teams) if (t.syncs.size() != teams[0].syncs.size()) { teams.resize(1); break; }
    auto end_of = [](const ggml_node_time & e) { return e.t_start + e.work_ns + e.wait_ns; };
    auto sync   = [&](int64_t t0, int64_t t1) { ggml_node_time e = {}; e.kind = GGML_TIME_SYNC; e.t_start = t0; e.work_ns = t1 - t0; f(e); };
    size_t cur = 0;
    for (size_t k = 1; k < teams.size(); ++k) if (end_of(teams[k].entries[teams[k].i - 1]) > end_of(teams[cur].entries[teams[cur].i - 1])) cur = k;
    if (cur > 0) sync(end_of(teams[cur].entries[teams[cur].i - 1]), t_end); // the caller waits for another rank
    for (size_t n_sync = teams[0].syncs.size();;) {
        auto & t = teams[cur];
        if (t.i == 0) {
            if (cur > 0) sync(t_start, t.entries[0].t_start); // another rank has to wake up
            return;
        }
        const auto & e = t.entries[--t.i];
        if (e.kind != GGML_TIME_SYNC || teams.size() == 1) {
            f(e);
            continue;
        }
        --n_sync;
        for (size_t k = 0; k < teams.size(); ++k) if (teams[k].entries[teams[k].syncs[n_sync]].t_start > teams[cur].entries[teams[cur].syncs[n_sync]].t_start) cur = k;
        teams[cur].i = teams[cur].syncs[n_sync];
        sync(teams[cur].entries[teams[cur].i].t_start, std::max(end_of(e), teams[cur].entries[teams[cur].i].t_start));
    }
}

void llama_decode_stats::add(int n_teams, int64_t t_start, int64_t t_end) {
    auto & c = *cur;
    int64_t rest = t_end - t_start;
    c.graph_ns += rest;
    critical_path(n_teams, t_start, t_end, [&](const ggml_node_time & e) {
        const int64_t ns = e.work_ns + e.wait_ns;
        auto add_to = [&](op_time & t) {
            t.n++;
            t.prep_ns += e.prep_ns;
            t.work_ns += e.work_ns;
            t.wait_ns += e.wait_ns;
        };
        rest -= ns;
        const auto family = family_of(e);
        add_to(c.family[family]);
        c.width_ns[cur_width][family] += ns;
        if (profile > 1 && e.node) add_to(c.nodes[node_key(e.node)]);
    });
    c.family[LLAMA_FAMILY_DISPATCH].work_ns += rest;
    c.width_ns[cur_width][LLAMA_FAMILY_DISPATCH] += rest;
    // the multiplications of all ranks, and the time of each
    int rank = 0, n_ranks = 0;
    for (int k = 0; k < n_teams; ++k) n_ranks += ggml_instr_record_team(k)->n > 0;
    for (int k = 0; k < n_teams; ++k) {
        const auto * team = ggml_instr_record_team(k);
        if (team->n == 0) continue;
        for (int i = 0; i < team->n; ++i) {
            const auto & e = team->entries[i];
            auto add_to = [&](op_time & t) {
                t.macs += e.macs;
                if (n_ranks > 1 && rank < 2) t.rank_ns[rank] += e.work_ns + e.wait_ns;
            };
            add_to(c.family[family_of(e)]);
            if (profile > 1 && e.node) add_to(c.nodes[node_key(e.node)]);
        }
        ++rank;
    }
}

llama_decode_stats::recording::recording(llama_decode_stats * s) : stats(s && s->profile && s->cur ? s : nullptr) {
    if (stats && !ggml_instr_record_begin()) stats = nullptr; // another context is being evaluated
    if (stats) t_start = ggml_time_ns();
}

llama_decode_stats::recording::~recording() {
    if (!stats) return;
    const int64_t t_end = ggml_time_ns();
    const int n_teams = ggml_instr_record_end();
    stats->lap(COMPUTE);
    stats->add(n_teams, t_start, t_end);
    stats->lap(PROFILE);
}

// ------------------------------------------------------------------------------------- recurrent state and sampling

llama_decode_stats::save_timer::~save_timer() {
    if (!stats) return;
    stats->replay = false; // a new draft
    stats->saves++;
    stats->save_ns += ggml_time_ns() - t_start;
}

static thread_local llama_decode_stats::restore_timer * tl_restore = nullptr;

llama_decode_stats::restore_timer::restore_timer(llama_decode_stats * stats) : stats(stats), t_start(ggml_time_ns()), t_last(t_start) {
    if (stats) tl_restore = this;
}

llama_decode_stats::restore_timer::~restore_timer() {
    if (!stats) return;
    tl_restore = nullptr;
    stats->restores++;
    stats->restore_ns += ggml_time_ns() - t_start;
}

void llama_decode_stats::restore_lap(restore_part p, int64_t bytes) {
    if (!tl_restore) return;
    const int64_t t = ggml_time_ns();
    auto & s = *tl_restore->stats;
    s.restore_part_ns[p] += t - tl_restore->t_last;
    s.restore_bytes += bytes;
    if (p == RESTORE_COPY) s.restore_laps++;
    tl_restore->t_last = t;
}

llama_sampling_timer::llama_sampling_timer(const llama_context * ctx, llama_decode_stats::sampling_part p) : stats(ctx->decode_stats.get()), cur(p) {
    t_start = stats ? ggml_time_ns() : 0;
}

void llama_sampling_timer::next(llama_decode_stats::sampling_part p) {
    if (!stats) return;
    const int64_t t = ggml_time_ns();
    stats->sampling_n[cur]++;
    stats->sampling_ns[cur] += t - t_start;
    cur = p;
    t_start = t;
}

void llama_sampling_timer::stop() {
    next(cur);
    stats = nullptr;
}

// ---------------------------------------------------------------------------------------------------------- printing

static const char * phase_names[LLAMA_PHASE_COUNT] = { "prefill", "decode", "verification", "replay", "MTP_warmup", "MTP_update", "MTP_draft" };
static const char * family_names[LLAMA_FAMILY_COUNT] = {
    "embeddings", "mtp_in", "attn_in", "attn_out", "attention", "delta_net", "recurrent", "moe_routing", "experts_up", "experts_down",
    "experts_sum", "ffn_up", "ffn_down", "norm", "output", "elementwise", "tp_reduce", "tp_copy", "tp_sync", "region_enter", "region_exit", "dispatch" };

void llama_decode_stats::print_profile(const char * name, const counters & c) const {
    if (!c.graph_ns) return;
    const double ms = 1e6*c.evals;
    int64_t sum = 0;
    for (const auto & t : c.family) sum += t.work_ns + t.wait_ns;
    const auto & sync = c.family[LLAMA_FAMILY_SYNC];
    fprintf(stderr, "DECODE PROFILE: %-12s graph_ms %.3f sum_ms %.3f per eval, ranks wait %.3f %.3f\n", name, c.graph_ns/ms, sum/ms,
            sync.rank_ns[0]/ms, sync.rank_ns[1]/ms);
    auto line = [&](const char * what, const char * key, const op_time & t) {
        fprintf(stderr, "DECODE PROFILE: %-12s %s %s n %.1f ms %.4f prep %.4f wait %.4f gmac %.4f rank0 %.4f rank1 %.4f\n", name, what, key,
                (double) t.n/c.evals, (t.work_ns + t.wait_ns)/ms, t.prep_ns/ms, t.wait_ns/ms, t.macs/1e9/c.evals, t.rank_ns[0]/ms, t.rank_ns[1]/ms);
    };
    for (int f = 0; f < LLAMA_FAMILY_COUNT; ++f) {
        const auto & t = c.family[f];
        if (print_zero || t.n || t.work_ns || t.rank_ns[0] || t.rank_ns[1]) line("family", family_names[f], t);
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
    if (sampling_n[PICK]) {
        auto ms = [&](sampling_part p) { return sampling_ns[p]/1e6/sampling_n[PICK]; };
        fprintf(stderr, "DECODE STATS: sampling     picks %lld ms %.3f each: candidates %.3f penalties %.3f rest %.3f (inside `before`)\n",
                (long long) sampling_n[PICK], ms(PICK), ms(CANDIDATES), ms(PENALTIES), ms(PICK) - ms(CANDIDATES) - ms(PENALTIES));
    }
    if (sampling_n[DRAFT_PICK]) {
        fprintf(stderr, "DECODE STATS: draft_picks  picks %lld ms %.3f each (inside `before`)\n",
                (long long) sampling_n[DRAFT_PICK], sampling_ns[DRAFT_PICK]/1e6/sampling_n[DRAFT_PICK]);
    }
    if (saves || restores) {
        fprintf(stderr, "DECODE STATS: checkpoints  saved %lld, %.3f ms each; restored %lld, %.3f ms each (inside `before`)\n",
                (long long) saves, saves ? save_ns/1e6/saves : 0.0, (long long) restores, restores ? restore_ns/1e6/restores : 0.0);
    }
    if (restore_laps) {
        fprintf(stderr, "DECODE STATS: state_copy   n %lld ms each: setup %.3f sync %.3f copy %.3f, %.1f MB, %.1f GB/s\n", (long long) restore_laps,
                restore_part_ns[RESTORE_SETUP]/1e6/restore_laps, restore_part_ns[RESTORE_SYNC]/1e6/restore_laps, restore_part_ns[RESTORE_COPY]/1e6/restore_laps,
                restore_bytes/1e6/restore_laps, restore_part_ns[RESTORE_COPY] ? (double) restore_bytes/restore_part_ns[RESTORE_COPY] : 0.0);
    }
    if (idle_us) fprintf(stderr, "DECODE STATS: idle         %.1f ms in pauses of more than 100 ms\n", idle_us/1000.0);
    reset();
}

bool llama_decode_stats_reset(llama_context * ctx) {
    ggml_barrier_stats_reset();
    if (ctx->decode_stats) ctx->decode_stats->reset();
    return ctx->decode_stats || ggml_barrier_stats_per_request();
}

void llama_decode_stats_print(llama_context * ctx) {
    if (ctx->decode_stats) ctx->decode_stats->print();
    ggml_barrier_stats_print();
}

void llama_decode_stats_set_replay(llama_context * ctx, bool on) {
    if (ctx->decode_stats) ctx->decode_stats->set_replay(on);
}
