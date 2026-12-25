#pragma once

// Where the time of llama_decode goes, by the purpose of the evaluation. LLAMA_DECODE_STATS=1 turns it on (so does
// GGML_NUMA_TP_STATS=1); the counters are printed when the context is freed. Works in every NUMA mode, to compare
// them. The target and the MTP layer have contexts of their own, and so have their counters.

#include <cstdint>
#include <memory>

// same order as ggml_numa_tp_phase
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

struct llama_decode_stats {
    enum part {
        BEFORE,  // since the last evaluation of any context: sampling, server, state restore
        PREPARE, // find KV cells, compare with the last graph
        BUILD,   // build a graph that could not be reused
        ALLOC,   // split and allocate it
        INPUTS,
        COMPUTE,
        LOGITS,  // copy to the context
        HIDDEN,  // copy to the context
        N_PARTS,
    };
    struct counters {
        int64_t evals = 0, tokens = 0, outputs = 0, builds = 0;
        int64_t width[9] = {0}, width_builds[9] = {0}; // by number of tokens, [0]: more than 8
        int64_t us[N_PARTS] = {0};
    };
    counters phase[LLAMA_PHASE_COUNT];
    int64_t saves = 0, save_us = 0, restores = 0, restore_us = 0; // checkpoints of the recurrent state
    bool    replay = false; // the next evaluation of the target repeats accepted tokens

    static std::unique_ptr<llama_decode_stats> create(); // NULL if the statistics are off

    void enter();                                                 // llama_decode starts
    void begin(llama_decode_phase p, int n_tokens, int n_outputs); // one micro-batch
    void lap(part p);                                             // adds the time since the last call
    void built();
    void leave();
    void print();

private:
    int64_t t_last = 0, t_before = 0;
    counters * cur = nullptr;
    int cur_width = 0;
};
