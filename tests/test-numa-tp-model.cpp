// --numa tp on a real model, compared with a run without NUMA options. Not run by ctest: it needs a GGUF file.
//
//   test-numa-tp-model model.gguf ref out.bin [threads]          reference, any machine
//   test-numa-tp-model model.gguf tp  out.bin [threads] [limit]  same steps on two NUMA nodes, compares the logits
//   test-numa-tp-model model.gguf plain out.bin [threads]        same steps without NUMA, but in small batches
//
// Options after the limit: `repack` (like -rtr), `mtprot` (like -mtprot iq4_xs; give it to `ref` as well).
// The MTP layer is tested if the file has one.
//
// All runs evaluate the same tokens, so an early difference cannot send them down different texts. `limit` is the
// largest mean KL divergence accepted over all rows (default 0.01). Quantized models never match exactly: the
// partial sums are rounded in another order. `plain` shows how much rounding alone changes for this model: the
// result of `tp` should be of the same size.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "llama-spec-features.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

static bool g_tp = false;
static bool g_compare = false;
static double g_kl_sum = 0, g_kl_max = 0;
static int g_rows = 0, g_same = 0;
static double g_nll_ref = 0, g_nll = 0; // of the next token
static int g_n_nll = 0;
static bool g_ok = true;
static double g_limit = 0.01;
static FILE * g_file = nullptr;
static int g_vocab = 0;

static void check(bool ok, const char * what) {
    if (!ok) { printf("FAILED: %s\n", what); g_ok = false; }
}

static llama_token token(int i) { return (llama_token) ((i*7919ll + 1013) % std::min(g_vocab, 50000)); }

// one step: evaluate tokens, then write (reference) or compare (tp) the logits
static void step(llama_context * ctx, const char * name, int first, int n, int pos, int seq = 0, bool all = true) {
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; ++i) {
        batch.token[i]     = token(first + i);
        batch.pos[i]       = pos + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq;
        batch.logits[i]    = all || i == n - 1;
    }
    batch.n_tokens = n;
    const int ret = llama_decode(ctx, batch);
    if (ret) { printf("FAILED: %s: llama_decode returned %d\n", name, ret); exit(1); }

    int rows = 0, same = 0;
    double kl_sum = 0, kl_max = 0;
    bool finite = true;
    std::vector<float> ref(g_vocab);
    for (int i = all ? 0 : n - 1; i < n; ++i) {
        const float * l = llama_get_logits_ith(ctx, i);
        if (!g_compare) { fwrite(l, sizeof(float), g_vocab, g_file); continue; }
        if (fread(ref.data(), sizeof(float), g_vocab, g_file) != (size_t) g_vocab) { printf("FAILED: %s: the reference is too short\n", name); exit(1); }
        double za = 0, zb = 0, kl = 0;
        const float ma = *std::max_element(ref.begin(), ref.end()), mb = *std::max_element(l, l + g_vocab);
        for (int j = 0; j < g_vocab; ++j) { za += exp((double) ref[j] - ma); zb += exp((double) l[j] - mb); finite &= std::isfinite(l[j]); }
        for (int j = 0; j < g_vocab; ++j) {
            const double la = ref[j] - ma - log(za), lb = l[j] - mb - log(zb);
            kl += exp(la)*(la - lb);
        }
        if (i + 1 < n) {
            const int next = batch.token[i + 1];
            g_nll_ref -= ref[next] - ma - log(za);
            g_nll     -= l[next]   - mb - log(zb);
            ++g_n_nll;
        }
        same += std::max_element(ref.begin(), ref.end()) - ref.begin() == std::max_element(l, l + g_vocab) - l;
        kl_sum += kl; kl_max = std::max(kl_max, kl); ++rows;
    }
    if (g_compare) {
        g_kl_sum += kl_sum; g_kl_max = std::max(g_kl_max, kl_max); g_rows += rows; g_same += same;
        printf("%-34s mean KL %.2e, max %.2e, same top token %d/%d\n", name, kl_sum/rows, kl_max, same, rows);
        check(finite, "logits are finite");
    }
    llama_batch_free(batch);
}

// the rank tensors, put back together, are the bytes of the file
static void check_weights(const char * path, llama_model * model) {
    gguf_context * gguf = gguf_init_from_file(path, {true, nullptr});
    FILE * f = fopen(path, "rb");
    check(gguf && f, "open the GGUF file");
    if (!gguf || !f) exit(1);
    int n_split = 0, n_other = 0, n_bad = 0;
    for (int i = 0; i < gguf_get_n_tensors(gguf); ++i) {
        ggml_tensor * t = llama_get_model_tensor(model, gguf_get_tensor_name(gguf, i));
        if (!t) continue; // not loaded, e.g. MTP layers
        std::vector<char> a(ggml_nbytes(t)), b(ggml_nbytes(t));
#ifdef _WIN32
        _fseeki64(f, gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, i), SEEK_SET);
#else
        fseeko(f, gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, i), SEEK_SET);
#endif
        if (fread(a.data(), 1, a.size(), f) != a.size()) { check(false, "read the GGUF file"); break; }
        ggml_backend_tensor_get(t, b.data(), 0, b.size());
        if (a != b) { printf("%s differs from the file\n", t->name); ++n_bad; }
        ++(t->extra ? n_split : n_other);
    }
    printf("weights: %d partitioned or replicated, %d stored once, %d wrong\n", n_split, n_other, n_bad);
    check(n_split > 0, "the model is partitioned");
    check(n_bad == 0, "the weights equal the file");
    fclose(f);
    gguf_free(gguf);
}

// Cancel the verification of a draft: the recurrent state goes back to the checkpoint and the sequence goes on.
static void test_cancelled_verification(llama_model * model, llama_context_params cparams) {
    static int calls, limit;
    for (int stop_after : {0, 40, 90}) {
        std::unique_ptr<llama_context, void (*)(llama_context *)> ctx(llama_init_from_model(model, cparams), llama_free);
        check(ctx != nullptr, "create a context");
        if (!ctx) return;
        step(ctx.get(), "cancelled draft: prompt", 0, 40, 0, 0, false);
        llama_ckpt_data ckpt = {};
        const int mode = LLAMA_SPEC_CKPT_GPU_FALLBACK; // keeps the state from before the draft
        check(llama_spec_ckpt_init(ctx.get(), ckpt, mode, 6) == mode && llama_spec_ckpt_save(ctx.get(), ckpt, 0), "save a checkpoint");
        calls = 0;
        limit = stop_after;
        std::vector<llama_token> draft(4);
        for (int i = 0; i < 4; ++i) draft[i] = token(1600 + i);
        llama_set_abort_callback(ctx.get(), [](void *) { return __atomic_add_fetch(&calls, 1, __ATOMIC_RELAXED) > limit; }, nullptr);
        check(llama_decode(ctx.get(), llama_batch_get_one(draft.data(), 4, 40, 0)) == 0, "a cancelled verification returns 0");
        llama_set_abort_callback(ctx.get(), nullptr, nullptr);
        check(calls > stop_after, "the verification was cancelled");
        check(llama_spec_ckpt_restore_ex(ctx.get(), ckpt, 0, 40, 0) == LLAMA_SPEC_CKPT_RESTORE_BASE_REPLAY_REQUIRED, "restore the checkpoint");
        llama_spec_ckpt_discard(ctx.get(), ckpt);
        step(ctx.get(), "after a cancelled verification", 1600, 4, 40);
    }
}

static bool has_mtp(const char * path) {
    gguf_context * gguf = gguf_init_from_file(path, {true, nullptr});
    bool found = false;
    for (int i = 0; gguf && i < gguf_get_n_kv(gguf); ++i) {
        found |= strstr(gguf_get_key(gguf, i), ".nextn_predict_layers") && gguf_get_kv_type(gguf, i) == GGUF_TYPE_UINT32 && gguf_get_val_u32(gguf, i) > 0;
    }
    if (gguf) gguf_free(gguf);
    return found;
}

// The graphs of speculative decoding with MTP: the prompt, drafts of up to 3 tokens, their verification with
// changing batch sizes, and the update of the MTP cache.
static void test_mtp(llama_model * model, llama_context_params cparams) {
    cparams.mtp        = true;
    cparams.embeddings = true;
    std::unique_ptr<llama_context, void (*)(llama_context *)> target(llama_init_from_model(model, cparams), llama_free);
    cparams.mtp_op_type = MTP_OP_WARMUP;
    std::unique_ptr<llama_context, void (*)(llama_context *)> mtp(llama_init_from_model(model, cparams), llama_free);
    check(target && mtp, "create the contexts for MTP");
    if (!target || !mtp) return;
    const int n_embd = llama_model_n_embd(model);
    auto hidden_of = [&](llama_context * ctx, int first, int n) {
        std::vector<float> h;
        for (int i = first; i < first + n; ++i) {
            const float * row = llama_get_embeddings_ith(ctx, i);
            if (!row) { check(false, "hidden states"); exit(1); }
            h.insert(h.end(), row, row + n_embd);
        }
        return h;
    };
    auto run_mtp = [&](llama_mtp_op_type op, const std::vector<float> & hidden, const char * name, int first, int n, int pos, bool all) {
        llama_set_mtp_op_type(mtp.get(), op);
        check(llama_set_draft_input_hidden_state_copy(mtp.get(), hidden.data(), hidden.size()), "set the hidden states");
        step(mtp.get(), name, first, n, pos, 0, all);
    };
    step(target.get(), "MTP: prompt of the target", 0, 40, 0);
    std::vector<float> hidden = hidden_of(target.get(), 0, 40);
    llama_set_mtp_op_type(mtp.get(), MTP_OP_WARMUP);
    check(llama_set_draft_input_hidden_state_copy(mtp.get(), hidden.data(), hidden.size()), "set the hidden states");
    llama_batch prompt = llama_batch_init(40, 0, 1); // no outputs, it only fills the cache
    for (int i = 0; i < 40; ++i) {
        prompt.token[i]     = token(i + 1);
        prompt.pos[i]       = i;
        prompt.n_seq_id[i]  = 1;
        prompt.seq_id[i][0] = 0;
        prompt.logits[i]    = false;
    }
    prompt.n_tokens = 40;
    check(llama_decode(mtp.get(), prompt) == 0, "MTP over the prompt");
    llama_batch_free(prompt);
    int pos = 40;
    hidden = hidden_of(target.get(), 39, 1);
    for (int round = 0; round < 6; ++round) {
        const int n_draft = 1 + round % 3; // the target verifies 2, 3, 4, 2, ... tokens
        for (int i = 0; i < n_draft; ++i) {
            run_mtp(MTP_OP_DRAFT_GEN, hidden, "MTP: draft", 1800 + pos + i, 1, pos + i, true);
            hidden = hidden_of(mtp.get(), 0, 1);
        }
        llama_kv_cache_seq_rm(mtp.get(), 0, pos, -1);
        step(target.get(), ("MTP: verify " + std::to_string(n_draft + 1)).c_str(), 1800 + pos, n_draft + 1, pos);
        hidden = hidden_of(target.get(), 0, n_draft + 1);
        run_mtp(MTP_OP_UPDATE_ACCEPTED, hidden, "MTP: update", 1801 + pos, n_draft + 1, pos, false);
        hidden.erase(hidden.begin(), hidden.end() - n_embd);
        pos += n_draft + 1;
    }
}

int main(int argc, char ** argv) {
    if (argc < 4 || (strcmp(argv[2], "ref") && strcmp(argv[2], "tp") && strcmp(argv[2], "plain"))) {
        printf("usage: %s model.gguf ref|tp|plain logits.bin [threads] [max mean KL] [repack] [mtprot]\n", argv[0]);
        return 1;
    }
    g_tp = !strcmp(argv[2], "tp");
    g_compare = strcmp(argv[2], "ref") != 0;
    const int n_threads = argc > 4 ? atoi(argv[4]) : 4;
    if (argc > 5) g_limit = atof(argv[5]);

    llama_backend_init();
#ifdef GGML_NUMA_SHARD
    if (g_tp) llama_numa_init(GGML_NUMA_STRATEGY_TP);
#endif
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }, nullptr);

    auto mparams = llama_model_default_params();
    mparams.use_mmap = false;
    mparams.mtp      = has_mtp(argv[1]);
    for (int i = 6; i < argc; ++i) {
        if      (!strcmp(argv[i], "repack")) mparams.repack_tensors    = true;
        else if (!strcmp(argv[i], "mtprot")) mparams.extra_output_type = GGML_TYPE_IQ4_XS;
        else { printf("unknown option %s\n", argv[i]); return 1; }
    }
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) return 1;
    g_vocab = llama_n_vocab(model);
    if (g_tp && !mparams.repack_tensors) check_weights(argv[1], model); // repacked weights cannot be read back
    g_file = fopen(argv[3], g_compare ? "rb" : "wb");
    if (!g_file) { printf("cannot open %s\n", argv[3]); return 1; }

    auto cparams = llama_context_default_params();
    cparams.n_ctx           = 1024;
    cparams.n_batch         = 256;
    cparams.n_ubatch        = g_compare && !g_tp ? 16 : 256;
    cparams.n_seq_max       = 2;
    cparams.flash_attn      = true;
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads;
    std::unique_ptr<llama_context, void (*)(llama_context *)> ctx(llama_init_from_model(model, cparams), llama_free);
    if (!ctx) return 1;
    auto x = ctx.get();

    // batch sizes on both sides of the points where graphs and kernels change
    int pos = 0;
    for (int n : {1, 31, 32, 33, 200}) {
        step(x, ("prefill " + std::to_string(n)).c_str(), pos, n, pos, 0, false);
        pos += n;
    }
    for (int i = 0; i < 16; ++i, ++pos) step(x, "decode", pos, 1, pos);

    // copies and edits of sequences
    llama_kv_cache_seq_cp(x, 0, 1, -1, -1);
    step(x, "second sequence", 1000, 3, pos, 1);
    step(x, "first sequence", 1100, 3, pos, 0);
    if (!llama_model_has_recurrent(model)) {
        check(llama_kv_cache_seq_rm(x, 1, -1, -1) && llama_kv_cache_seq_rm(x, 0, pos, -1), "remove the end of a sequence");
        step(x, "after removing the end", 1200, 3, pos);
        pos += 3;
        if (llama_supports_ctx_shift(x)) {
            llama_kv_cache_seq_rm(x, 0, 20, 30);
            llama_kv_cache_seq_add(x, 0, 30, -1, -10);
            pos -= 10;
            step(x, "after a context shift", 1300, 3, pos);
            pos += 3;
            llama_kv_cache_defrag(x);
            step(x, "after defragmentation", 1400, 3, pos);
        }
    }

    // save, clear, restore, also into a new context
    llama_kv_cache_clear(x);
    step(x, "after a reset", 0, 50, 0, 0, false);
    std::vector<uint8_t> state(llama_state_seq_get_size(x, 0, 0));
    state.resize(llama_state_seq_get_data(x, state.data(), state.size(), 0, 0));
    llama_kv_cache_clear(x);
    check(llama_state_seq_set_data(x, state.data(), state.size(), 0, 0) == state.size(), "restore a sequence");
    step(x, "restored sequence", 1500, 3, 50);
    ctx.reset();
    ctx.reset(llama_init_from_model(model, cparams));
    if (!ctx) return 1;
    x = ctx.get();
    check(llama_state_seq_set_data(x, state.data(), state.size(), 0, 0) == state.size(), "restore into a new context");
    step(x, "restored in a new context", 1500, 3, 50);

    // Cancel evaluations at the start, in the middle and near the end. The next one must be right again.
    // The callback is asked after every node, so a cancelled evaluation asks less often than a complete one.
    static int calls, limit;
    std::vector<llama_token> tokens(64);
    for (int i = 0; i < 64; ++i) tokens[i] = token(i);
    auto count_calls = [&](int stop_after) {
        calls = 0;
        limit = stop_after;
        llama_kv_cache_clear(x);
        llama_set_abort_callback(x, [](void *) { return __atomic_add_fetch(&calls, 1, __ATOMIC_RELAXED) > limit; }, nullptr);
        // a cancelled evaluation is not an error: there is no return value for it, and it is 0 in every NUMA mode
        check(llama_decode(x, llama_batch_get_one(tokens.data(), 64, 0, 0)) == 0, "a cancelled evaluation returns 0");
        llama_set_abort_callback(x, nullptr, nullptr);
        llama_kv_cache_clear(x);
        return calls;
    };
    const int all_calls = count_calls(1 << 30);
    // consecutive points hit the nodes before, at and after a sum
    for (int stop_after : {0, 1, all_calls/3, all_calls/3 + 1, all_calls/3 + 2, all_calls/3 + 3, all_calls/2, all_calls - all_calls/8}) {
        const int n = count_calls(stop_after);
        printf("cancelled after %d of %d nodes\n", n, all_calls);
        check(n > stop_after && n < all_calls, "the evaluation was cancelled");
        step(x, "after a cancelled evaluation", 0, 40, 0, 0, false);
    }

    // graphs of changing sizes, reused and rebuilt, in contexts that come and go
    for (int round = 0; round < 3; ++round) {
        ctx.reset();
        ctx.reset(llama_init_from_model(model, cparams));
        if (!ctx) return 1;
        x = ctx.get();
        pos = 0;
        for (int n : {40, 1, 1, 4, 4, 2, 1, 3, 17, 1}) { step(x, "changing batch size", pos, n, pos); pos += n; }
    }

    // speculative decoding: a draft of 4 is accepted in part, the recurrent state goes back to the accepted token
    if (llama_model_has_recurrent(model)) {
        for (int mode : {LLAMA_SPEC_CKPT_PER_STEP, LLAMA_SPEC_CKPT_GPU_FALLBACK, LLAMA_SPEC_CKPT_CPU}) {
            for (int accepted = 0; accepted < 5; ++accepted) {
                ctx.reset(llama_init_from_model(model, cparams));
                if (!ctx) return 1;
                x = ctx.get();
                step(x, "draft: prompt", 0, 40, 0, 0, false);
                llama_ckpt_data ckpt = {};
                check(llama_spec_ckpt_init(x, ckpt, mode, 6) == mode && llama_spec_ckpt_save(x, ckpt, 0), "save a checkpoint");
                step(x, "draft: verification", 1600, 5, 40);
                if (accepted < 4) { // a full acceptance keeps the state
                    const auto res = llama_spec_ckpt_restore_ex(x, ckpt, 0, 40, accepted);
                    check(res != LLAMA_SPEC_CKPT_RESTORE_FAILED, "restore a checkpoint");
                    if (res == LLAMA_SPEC_CKPT_RESTORE_BASE_REPLAY_REQUIRED) step(x, "draft: replay", 1600, accepted + 1, 40, 0, false);
                }
                llama_spec_ckpt_discard(x, ckpt);
                step(x, ("draft: accepted " + std::to_string(accepted) + ", mode " + std::to_string(mode)).c_str(), 1700, 2, 41 + accepted);
            }
        }
    }

    ctx.reset();
    if (llama_model_has_recurrent(model)) test_cancelled_verification(model, cparams);
    if (mparams.mtp) test_mtp(model, cparams);
    llama_free_model(model);
    fclose(g_file);
    if (g_compare) {
        printf("all rows: mean KL %.2e, max %.2e, same top token %d/%d\n", g_kl_sum/g_rows, g_kl_max, g_same, g_rows);
        printf("perplexity of the fixed tokens: %.6g, reference %.6g\n", exp(g_nll/g_n_nll), exp(g_nll_ref/g_n_nll));
        check(g_kl_sum/g_rows <= g_limit, "KL divergence is within the limit");
    }
    printf("test-numa-tp-model: %s\n", !g_compare ? "reference written" : g_ok ? "ok" : "FAILED");
    return g_ok ? 0 : 1;
}
