#pragma once

// Where the time of llama_decode goes, by the purpose of the evaluation. Works in every NUMA mode, to compare them.
// LLAMA_DECODE_STATS=1 (or GGML_NUMA_TP_STATS=1): time of the steps of llama_decode.
// LLAMA_DECODE_PROFILE=1: also the time inside the graphs, by kind of operation. 2: also every node of a layer by name.
//
// The counters belong to a context. They are printed when it is freed, and the server prints and resets them after every
// request. Evaluations that only warm up the model do not count. A context that takes turns with another one, like the
// one of the MTP layer with the target, shares its clock, so the time between two evaluations is counted once.

#include "ggml-profile.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct ggml_numa_tp_stats;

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
    LLAMA_FAMILY_SUM,          // --numa tp: all-reduce
    LLAMA_FAMILY_COPY,         // --numa tp: inputs of a segment
    LLAMA_FAMILY_SYNC,         // --numa tp: the last rank has arrived, until it continues
    LLAMA_FAMILY_PLAN,         // --numa tp: look up or prepare a segment
    LLAMA_FAMILY_SUBMIT,       // --numa tp: the caller hands over the work
    LLAMA_FAMILY_WAKE,         // --numa tp: from there until the last rank runs
    LLAMA_FAMILY_FINISH,       // --numa tp: the last rank is done, until the caller continues
    LLAMA_FAMILY_ENTER,        // start of parallel regions until all workers are there
    LLAMA_FAMILY_EXIT,         // end of parallel regions
    LLAMA_FAMILY_DISPATCH,     // everything else between the nodes
    LLAMA_FAMILY_COUNT,
};
llama_op_family llama_family_of(const ggml_tensor * node);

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
    // Wall time. With two ranks only the one that arrives last at a synchronization point counts, see
    // ggml_numa_tp_profile; `rank` has the work of both.
    struct op_time {
        int64_t n = 0, macs = 0, prep_ns = 0, work_ns = 0, wait_ns = 0, rank_ns[2] = {0, 0};
    };
    struct counters {
        int64_t evals = 0, tokens = 0, outputs = 0, builds = 0;
        int64_t width[9] = {0}, width_builds[9] = {0}; // by number of tokens, [0]: more than 8
        int64_t us[N_PARTS] = {0};
        int64_t graph_ns = 0, rank_wait_ns[2] = {0, 0};
        std::array<op_time, LLAMA_FAMILY_COUNT> family;
        std::array<int64_t, LLAMA_FAMILY_COUNT> width_ns[9] = {}; // the time of `family` by number of tokens
        std::map<std::string, op_time> nodes;
    };
    counters phase[LLAMA_PHASE_COUNT];
    int64_t saves = 0, save_us = 0, restores = 0, restore_us = 0; // checkpoints of the recurrent state
    int64_t idle_us = 0;    // pauses of more than 100 ms between two evaluations
    bool    replay = false; // the next evaluation of the target repeats accepted tokens

    static std::unique_ptr<llama_decode_stats> create(); // NULL if the statistics are off

    void share_clock(llama_decode_stats & other) { last_end = other.last_end; }

    void enter();                                                 // llama_decode starts
    void begin(llama_decode_phase p, int n_tokens, int n_outputs); // one micro-batch
    void lap(part p);                                             // adds the time since the last call
    void built();
    void leave();
    void reset();                                                 // time counts from now on
    void print();

    // Records the graph that is computed while it exists. tp: the executor of --numa tp, or NULL
    struct recording {
        recording(llama_decode_stats * stats, ggml_numa_tp_stats * tp);
        ~recording();
        llama_decode_stats * stats;
        ggml_numa_tp_stats * tp;
        ggml_compute_profile entries = {};
        int64_t t_start = 0;
    };

private:
    int64_t t_last = 0, t_before = 0;
    counters * cur = nullptr;
    int cur_width = 0;
    int profile = 0; // LLAMA_DECODE_PROFILE
    std::shared_ptr<int64_t> last_end = std::make_shared<int64_t>(0); // of the contexts that share this clock
    std::vector<ggml_node_time> nodes; // of the last graph
    std::shared_ptr<struct ggml_numa_tp_profile> tp_profile;

    void add(const ggml_node_time * path, size_t n, int64_t wall_ns, const ggml_numa_tp_profile * ranks);
    void print_profile(const char * name, const counters & c) const;
};
