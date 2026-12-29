#pragma once

// Where the time of llama_decode goes, by the purpose of the evaluation, in every NUMA mode. Built with
// -DGGML_INSTRUMENTATION=ON, otherwise the hooks are empty.
// LLAMA_DECODE_STATS=1: time of the steps of llama_decode, of the sampling and of the state restores.
// LLAMA_DECODE_PROFILE=1: also the time inside the graphs, by kind of operation. 2: also every node of a layer by name.
// LLAMA_DECODE_ZERO=1: with a line for every kind, also those that did not occur, like tp_reduce without --numa tp.
//
// With --numa tp two ranks work at the same time, and the one that arrives last at a meeting point decides how long it
// takes. The times are those of that rank (the critical path), so they add up to the time of the graph. rank0 and rank1
// are the work of each rank, and for tp_sync how long it waited. dispatch is what is left in every mode.
//
// The counters belong to a context. They are printed when it is freed, and the server prints and resets them after every
// request. Evaluations that only warm up the model do not count. A context that takes turns with another one, like the
// one of the MTP layer with the target, shares its clock, so the time between two evaluations is counted once.

#ifndef GGML_INSTRUMENTATION
#define LLAMA_INSTR(...)
#define LLAMA_STATS(ctx, call)
#else
#define LLAMA_INSTR(...) __VA_ARGS__
#define LLAMA_STATS(ctx, call) do { if (auto * stats_ = (ctx).decode_stats.get()) stats_->call; } while (0)

#include "llama.h"
#include "ggml-instrumentation.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

enum llama_decode_phase {
    LLAMA_PHASE_PREFILL,
    LLAMA_PHASE_DECODE,     // one token
    LLAMA_PHASE_VERIFY,     // a few tokens, all with an output: checks a draft
    LLAMA_PHASE_REPLAY,     // accepted tokens again, after the recurrent state was restored
    LLAMA_PHASE_MTP_WARMUP, // MTP layer over the prompt
    LLAMA_PHASE_MTP_UPDATE, // MTP layer over accepted tokens
    LLAMA_PHASE_MTP_DRAFT,
    LLAMA_PHASE_COUNT,
};

// Kinds of operations
enum llama_op_family {
    LLAMA_FAMILY_INPUT,        // embeddings
    LLAMA_FAMILY_MTP_IN,       // MTP layer: combine the embeddings and the hidden state
    LLAMA_FAMILY_ATTN_IN,      // Q, K, V (and the gate of recurrent layers)
    LLAMA_FAMILY_ATTN_OUT,
    LLAMA_FAMILY_ATTN,         // flash attention, KV cache, rope
    LLAMA_FAMILY_DELTA_NET,
    LLAMA_FAMILY_RECURRENT,    // convolution, alpha, beta, state of the recurrent layers
    LLAMA_FAMILY_ROUTING,      // MoE: choose the experts and their weights
    LLAMA_FAMILY_EXPERTS_UP,   // up and gate
    LLAMA_FAMILY_EXPERTS_DOWN,
    LLAMA_FAMILY_EXPERTS_SUM,  // combine the selected experts
    LLAMA_FAMILY_FFN_UP,       // dense and shared expert: up and gate
    LLAMA_FAMILY_FFN_DOWN,
    LLAMA_FAMILY_NORM,
    LLAMA_FAMILY_OUTPUT,       // logits
    LLAMA_FAMILY_OTHER,        // residual and other elementwise operations
    LLAMA_FAMILY_REDUCE,       // --numa tp: add the partial results of the ranks
    LLAMA_FAMILY_COPY,         // copy inputs between the ranks, or to another backend
    LLAMA_FAMILY_SYNC,         // --numa tp: the ranks meet, from the arrival of the last one until it continues
    LLAMA_FAMILY_ENTER,        // start the threads of a graph
    LLAMA_FAMILY_EXIT,         // end them
    LLAMA_FAMILY_DISPATCH,     // everything else between the nodes: scheduler, plans
    LLAMA_FAMILY_COUNT,
};

struct llama_decode_stats {
    enum part {
        BEFORE,  // since the last evaluation: sampling, server, state restore
        PREPARE, // find KV cells, compare with the last graph
        BUILD,   // build a graph that could not be reused
        ALLOC,   // split and allocate it
        INPUTS,
        COMPUTE,
        PROFILE, // LLAMA_DECODE_PROFILE: sort the times of the nodes
        LOGITS,  // copy to the context
        HIDDEN,  // copy to the context
        N_PARTS,
    };
    // All of these are inside BEFORE
    enum sampling_part {
        PICK,       // the whole choice of a token, with the next two
        CANDIDATES, // copy the logits, add biases, list all tokens
        PENALTIES,
        DRAFT_PICK, // a token of the draft
        N_SAMPLING_PARTS,
    };
    enum restore_part { RESTORE_SETUP, RESTORE_SYNC, RESTORE_COPY, N_RESTORE_PARTS };

    struct op_time {
        int64_t n = 0, macs = 0, prep_ns = 0, work_ns = 0, wait_ns = 0;
        int64_t rank_ns[2] = {0, 0}; // --numa tp
    };
    struct counters {
        int64_t evals = 0, tokens = 0, outputs = 0, builds = 0;
        int64_t width[9] = {0}, width_builds[9] = {0}; // by number of tokens, [0]: more than 8
        int64_t us[N_PARTS] = {0};
        int64_t graph_ns = 0;
        std::array<int64_t, LLAMA_FAMILY_COUNT> width_ns[9] = {}; // the time of `family` by number of tokens
        std::array<op_time, LLAMA_FAMILY_COUNT> family;
        std::map<std::string, op_time> nodes;
    };

    static std::unique_ptr<llama_decode_stats> create(); // NULL if the statistics are off

    void share_clock(llama_decode_stats & other) { last_end = other.last_end; }

    void enter();                                              // llama_decode starts
    void begin(const llama_context & ctx, int n_tokens, bool last); // one micro-batch. last: of this llama_decode
    void lap(part p);                                          // adds the time since the last call
    void built();
    void leave();
    void reset();                                              // time counts from now on
    void print();                                              // and reset
    void set_replay(bool on) { replay = on; }                  // the next evaluation of the target repeats accepted tokens

    // Records the graph that is computed while it exists
    struct recording {
        explicit recording(llama_decode_stats * stats);
        ~recording();
        llama_decode_stats * stats;
        int64_t t_start = 0;
    };

    struct save_timer {
        explicit save_timer(llama_decode_stats * stats) : stats(stats), t_start(ggml_time_ns()) {}
        ~save_timer();
        llama_decode_stats * stats;
        int64_t t_start;
    };
    // restore_lap() counts for the restore_timer of this thread, if there is one
    struct restore_timer {
        explicit restore_timer(llama_decode_stats * stats);
        ~restore_timer();
        llama_decode_stats * stats;
        int64_t t_start, t_last;
    };
    static void restore_lap(restore_part p, int64_t bytes = 0);

private:
    friend struct llama_sampling_timer;

    counters phase[LLAMA_PHASE_COUNT];
    int64_t saves = 0, save_ns = 0, restores = 0, restore_ns = 0; // checkpoints of the recurrent state
    int64_t restore_part_ns[N_RESTORE_PARTS] = {0}, restore_laps = 0, restore_bytes = 0;
    int64_t sampling_n[N_SAMPLING_PARTS] = {0}, sampling_ns[N_SAMPLING_PARTS] = {0};
    int64_t idle_us = 0; // pauses of more than 100 ms between two evaluations
    bool    replay = false;

    int64_t t_last = 0, t_before = 0;
    counters * cur = nullptr;
    int cur_width = 0;
    int profile = 0; // LLAMA_DECODE_PROFILE
    std::shared_ptr<int64_t> last_end = std::make_shared<int64_t>(0); // of the contexts that share this clock
    bool print_zero = false; // LLAMA_DECODE_ZERO

    void add(int n_teams, int64_t t_start, int64_t t_end);
    void print_profile(const char * name, const counters & c) const;
};

// Adds the time until next(), stop() or the end of the scope to a part of the sampling
struct llama_sampling_timer {
    llama_sampling_timer(const llama_context * ctx, llama_decode_stats::sampling_part p);
    ~llama_sampling_timer() { stop(); }
    void next(llama_decode_stats::sampling_part p);
    void stop();
private:
    llama_decode_stats * stats;
    llama_decode_stats::sampling_part cur;
    int64_t t_start;
};

// Without statistics reset returns false and print does nothing. Printing also resets.
LLAMA_API bool llama_decode_stats_reset(llama_context * ctx);
LLAMA_API void llama_decode_stats_print(llama_context * ctx);
LLAMA_API void llama_decode_stats_set_replay(llama_context * ctx, bool on);

#endif // GGML_INSTRUMENTATION
