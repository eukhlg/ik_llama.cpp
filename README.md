# ik_llama.cpp with NUMA mirror and shard modes and faster decoding

This is a fork of [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) — itself a
performance-focused fork of [llama.cpp](https://github.com/ggerganov/llama.cpp) (see the
original README below) — that adds two NUMA modes for fast CPU inference on multi-socket /
multi-NUMA-node servers: **`--numa mirror`** keeps a full copy of the model on every node, and
**`--numa shard`** keeps on each node only the weight rows that node computes, for about half
the weight memory.

The NUMA mirroring code is borrowed from the upstream
[mikechambers84/ik_llama.cpp](https://github.com/mikechambers84/ik_llama.cpp/tree/numa-mirror)
`numa-mirror` branch by Mike Chambers. This fork merges it into current ik_llama.cpp `main`,
keeps it up to date (last sync: e7742f52, 2026-12-02), and adds the changes below. Several
general ones have since been merged upstream; they are marked with their pull request.

**For the NUMA mirror**

- **Coverage of newer ik_llama.cpp code paths:** the expert-chunking MoE kernels and fused
  up/gate ops read the node-local weight copies; the `-mtprot` requantized MTP output head
  is mirrored too.
- **Parallel KV/state replication:** writes to the mirrored KV cache and recurrent state are
  split across all threads by bytes instead of by rows.
- **Node-local recurrent state:** each slot's delta-net state is placed on the NUMA node that
  processes its heads, and a rollback after rejected MTP drafts copies each node's part on
  that node.
- **Node-local MTP checkpoints:** the per-step snapshots of the recurrent state, written in
  every verification pass and read back on rollback, are placed by the same head ranges
  before their first touch (they used to land wherever they were first cleared). Delta-net
  time per request −20%, rollback 2.2 → 1.7 ms, generation +3.7% (`LLAMA_CKPT_NUMA=0`
  restores the old placement).
- **Faster, stricter mirror setup:** the per-node weight and KV copies are made in parallel by
  each node's own CPUs (mirror copy 3.8 s instead of 20.7 s), and a mirror that does not fit
  in free RAM now fails at startup instead of silently running unmirrored
  (`LLAMA_NUMA_MIRROR_FALLBACK=1` restores the fallback).

With all changes, `--numa mirror` on two nodes generates 58.0 / 60.3 / 62.3 tok/s at MTP draft
1 / 2 / 3 (see [Mirror](#mirror)): 1.62–1.64× a single node and 1.79–1.84× both nodes without
mirroring, on the same upstream base.

**For the NUMA sharding**

- **`--numa shard`:** a weight mirror in which each node's copy holds only the rows that node
  computes, for large dense weights and MoE experts; small tensors, embeddings, the output heads
  and dense gate/up stay mirrored. On this model it saves 19.15 GiB of 45.6 GiB process memory
  (see [NUMA sharding](#numa-sharding)).
- **Fixed row ownership:** one boundary per tensor, independent of path and thread count
  (B = rows/2 rounded down to 16; per half for merged gate/up experts). Dense matmuls split their
  rows by node first, then among each node's threads; MoE experts take row chunks from a queue
  per node. Shard mode always uses this dispatch, for every batch size; with `--numa mirror` it
  is opt-in (`GGML_NUMA_OWNER_SPLIT`).
- **Fail-fast holes:** pages a node does not own are never backed and are inaccessible, so a
  read outside the plan stops the server instead of returning zeros. Kernels and a graph check
  name the op and tensor when a sharded weight would be read outside its owned path.
- **Bounded setup peak:** the node copies are filled in 512 MiB windows and each window's source
  pages are released right after, so loading peaks at about the final footprint (23.0 GiB)
  instead of the original plus all copies (41.8 GiB).

**General (also without the mirror)**

- **Faster delta-net (Qwen3-Next / Qwen3.5 / Qwen3.6 linear attention):** work is balanced
  by (head, row block), with an AVX-512 path.
- **Shared small-batch activation quantization:** with 1–3 tokens per graph (token
  generation, MTP), quantizing the activations is split into row chunks across all threads
  instead of one row per thread.
- **Split-K attention for multi-token decode** (merged upstream:
  [#3005](https://github.com/ikawrakow/ik_llama.cpp/pull/3005)): with MTP, decode graphs verify 2–4 tokens; the
  KV cache is now split across all threads for 2–7 query tokens too (previously only for one),
  so generation speed holds up at long context. The number of KV chunks is chosen to balance
  the threads (the old choice left e.g. 56 chunks for 24 threads), with chunks kept small
  enough to stay in L2 while each verified token re-reads them: flash attention is 7–22%
  faster per call at 0.5k–14k context.
- **Cheaper rollback after rejected MTP drafts** (merged upstream:
  [#3006](https://github.com/ikawrakow/ik_llama.cpp/pull/3006)): the ~66 MB recurrent (delta-net) state is
  restored by ggml's already running, pinned compute threads instead of one thread while all
  others wait (5.1 → 2.2 ms per restore).
- **Sampling fast path:** when the result provably depends only on the best token (greedy) or
  on the top-k logits (default sampler chain), the sampler works on the logits directly
  instead of building a 248k-entry candidate array per token (638 → 59 µs per call greedy,
  493 → 124 µs at temperature 0.7). It falls back to the full path whenever grammar, biases,
  probability output or equal logits could change the result, so tokens are identical.
  With repetition penalties on, it penalizes only the recent tokens, as the full path does
  since upstream [#3001](https://github.com/ikawrakow/ik_llama.cpp/pull/3001) (71 vs 669 µs
  per token greedy, 145 vs 484 µs at temperature 0.7). Upstream now has its own greedy shortcut for temperature 0 without penalties
  ([#3001](https://github.com/ikawrakow/ik_llama.cpp/pull/3001)) and a faster AVX2 top-1 ([#3022](https://github.com/ikawrakow/ik_llama.cpp/pull/3022)), which this
  fork uses; the remaining cases (greedy with penalties, top-k at temperature > 0) are
  proposed upstream in [#3007](https://github.com/ikawrakow/ik_llama.cpp/pull/3007) (open; +0.5–1.2% there, outputs identical).
- **Transparent huge pages** are requested for large CPU buffers (weights, KV cache), which
  otherwise get 4 KB pages with the common THP "madvise" setting.
- **Fix: SSM_CONV layout dispatch** on `src[3]` instead of `src[4]` (merged upstream:
  [#3003](https://github.com/ikawrakow/ik_llama.cpp/pull/3003)).

Together, the rollback and sampling changes raise generation speed by +5.7% (greedy) and +4.2%
(temperature 0.7); with repetition penalties on, the fast path adds +2.3% / +2.6% over the full
path. Output is byte-identical (see [MTP rollback and sampling](#mtp-rollback-and-sampling)).

## What it does

On a multi-socket machine, plain CPU inference scales poorly: the model weights live on one
NUMA node, so threads running on another socket read them *remotely* over the inter-socket
link (UPI / Infinity Fabric). That cross-socket traffic becomes the bottleneck — adding the
second socket's cores often gives little speedup, and can even make **token generation
slower** than using a single socket.

`--numa mirror` fixes this by keeping one **full, node-local copy** of the read-mostly data
on **every NUMA node**:

- **Model weights** are duplicated once per node.
- **The KV cache** is duplicated once per node (writes are replicated to all copies; reads
  stay local).
- **Inference threads are pinned per node** and only ever touch their node-local copies, so
  no model data is read across the inter-socket link.
- A **NUMA-aware hierarchical barrier** keeps the per-op thread synchronization (otherwise a
  major cross-socket cost during token generation) from becoming the new bottleneck.

Each socket then runs at its full *local* memory bandwidth, so a multi-socket box can
actually put all of its sockets to work. The gain is largest for **token generation**
(memory-bandwidth bound) and more modest for prompt processing (compute bound).

The trade-off is memory: mirroring uses **N× RAM** (N = number of NUMA nodes), so the model
has to fit that many times. Because of this, `--numa mirror` implies `--no-mmap`.

## How to use it

```
# auto-detect the NUMA nodes and mirror weights + KV across all of them
./build/bin/llama-cli -m model.gguf --numa mirror -t <total physical cores> -p "..."
```

- `--numa mirror` works in every tool that supports `--numa` (`llama-cli`, `llama-server`,
  `llama-bench`, …).
- `--numa-mirror <list>` selects *what* to mirror: `weights`, `kv`, `all` (default) or
  `none` — e.g. `--numa-mirror weights` to mirror only the weights. This component selector is
  available in the main tools (`llama-cli`, `llama-server`, …); `llama-bench` accepts
  `--numa mirror` only and always mirrors everything (`weights` + `kv`).
- **Requirements:** Linux, more than one NUMA node, and enough RAM to hold the model N times.
  For best results, disable kernel auto-balancing:
  `echo 0 | sudo tee /proc/sys/kernel/numa_balancing`.
- **Thread count:** token generation is memory-bandwidth bound and may peak *below* the full
  physical-core count; it can be worth sweeping `-t` to find the sweet spot for your machine.
- **Pin threads to CPUs:** add `-cr <cpus>` (e.g. `-cr 0-23`) so thread *i* runs on the
  *i*-th listed CPU. List node 0's CPUs first, then node 1's, matching the mirror's
  split of threads into one block per node. This cut barrier imbalance from 23.5% to
  16.7% of thread time in our tests.

- **Recommended for Qwen3.5 / Qwen3.6 MoE with MTP:**
  `--numa mirror -t <all cores> -cr <cpus> -rtr -mtprot iq4_xs -ub 1024 --spec-type mtp:n_max=3,p_min=0.75`.
  `-ub 1024` makes prompt processing 8–9% faster at 4k–8k tokens and costs nothing in
  generation (compute buffers grow from 0.5 to 1 GB).

**Switches for A/B tests** (environment variables; unset = the default behaviour):

| Variable | Effect |
|---|---|
| `LLAMA_SAMPLER_FAST=0` | no sampling fast path (upstream behaviour, including its greedy shortcut) |
| `LLAMA_CKPT_NUMA=0` | MTP checkpoints by first touch instead of node-local |
| `GGML_RESTORE_COPY_THREADS=<k>` | at most k copy threads per node for the state restore (0 = all) |
| `LLAMA_NUMA_MIRROR_FALLBACK=1` | run without mirroring if the mirror does not fit in RAM |
| `LLAMA_COMPUTE_BUF_NUMA=interleave\|node0\|node1` | NUMA placement of compute buffers (default: first touch; measured no effect) |
| `GGML_NUMA_OWNER_SPLIT=1\|2\|3` | with `--numa mirror`: node-owned rows for dense small batches (1), MoE experts (2) or both (3); always on with `--numa shard` |

The switches `IQK_FA_NO_MT_SPLIT`, `IQK_FA_OLD_CHUNKS`, `LLAMA_SERIAL_STATE_RESTORE` and
`LLAMA_RESTORE_OWN_THREADS`, used in the benchmarks below, were removed when upstream merged
those changes (#3005, #3006).

See [`examples/main/README.md`](examples/main/README.md) for the full list of `--numa` modes.

## NUMA sharding

`--numa shard` is a memory mode of the mirror: each node keeps only its own half of the rows of
the large weights. Shard mode has each node compute only its own rows, so it never needs the
other half.

![Memory per NUMA node with --numa shard](docs/images/numa-shard-memory.svg)

*Qwen3.6-35B-A3B Q4_K_M on two nodes, steady state: process pages per node, including the KV
cache and, on node 0, the compute buffers.*

### What it does

- **Rows are owned by node.** For every eligible tensor, node 0 owns rows [0, B) and node 1
  rows [B, end), with B = rows/2 rounded down to a multiple of 16. Merged gate/up experts are
  split per half, so matching gate and up rows stay on one node.
- **What is sharded:** 2D weights with ≥ 768 rows (divisible by 32) and ≥ 1 MiB, and MoE
  expert stacks (≥ 64 rows per unit, divisible by 32). On Qwen3.6-35B-A3B that is 113 dense
  and 123 expert tensors, 19.39 of 20.22 GiB.
- **What stays mirrored:** `token_embd` and `output` (read outside the graph), small tensors
  (norms, router, conv weights, the shared expert's up/gate), dense gate/up (the fused dense
  op has no owned path yet), weights that have views (e.g. merged QKV), the `-mtprot` output
  head and the KV cache.
- **Memory layout:** each node's copy keeps the buffer's full address layout; only its own
  rows, rounded out to whole 4 KiB pages, are backed by memory, and every other page is
  inaccessible. Node 0 reads its sharded rows from its own copy and its mirrored weights from
  the original buffer, whose sharded parts are released.
- **Dispatch:** every matmul over a sharded weight runs node-first: each node computes only
  its rows, with its own threads. Anything else that would read a sharded weight (another op,
  a fallback kernel, a whole-tensor copy) stops with an error naming the op and tensor.

### How to use it

```
./build/bin/llama-server -m model.gguf --numa shard -t <total physical cores> -cr <cpus> ...
```

- `--numa shard` replaces `--numa mirror` in `llama-cli`, `llama-server` and the other tools
  using the common arguments (not `llama-bench`). `--numa-mirror` still selects the KV cache;
  it must include `weights`.
- **Requirements:** Linux, exactly two NUMA nodes, and a high enough mapping limit: the sparse
  copies use about 128,000 memory mappings on this model, above the common default of 65,530.
  Startup checks it and asks you to raise it:
  `echo 1048576 | sudo tee /proc/sys/vm/max_map_count`.
- **Not supported in shard mode:** expert prefetch, the MoE cache, the guard audit, and a
  second context on the same model that would repack up/gate experts again.
- `LLAMA_NUMA_SHARD_WINDOW_MIB` (default 512, even, ≥ 16) sets the setup window size.

### Results

Same setup as [Benchmarks](#benchmarks); `--numa mirror` vs `--numa shard` with `-t 24 -cr 0-23
-rtr -mtprot iq4_xs -ub 1024 --spec-type mtp:n_max=3,p_min=0.75`, short and ~7k-token prompts,
temperature 0, six alternating paired starts (image 66da614c).

| | `--numa mirror` | `--numa shard` |
|---|---|---|
| Process memory, steady (GiB) | 45.62 | **26.47** (−19.15) |
| Process pages node 0 / node 1 (GiB) | 24.43 / 21.19 | **14.38 / 12.09** |
| Peak during load (GiB) | 42.14 | **22.99** |
| Generation, short / long prompt (tok/s) | 59.32 / 54.98 | 58.86 / 54.48 |
| Prompt processing, 7k tokens (tok/s) | 438 | **466** |

Outputs are identical. Generation is about 0.5% slower across three timing runs (paired
−0.05 to −0.86%), prompt processing 4–7% faster. The sharded weights use 4 KiB pages where the
mirror uses transparent huge pages (2.5 vs ~40 GiB); whether that explains the generation cost
is being measured.

## Diagnostics

Opt-in tools used to find and verify the changes above; all are off unless the variable is set.

| Tool | Scope | What it reports |
|---|---|---|
| `GGML_NUMA_BARRIER_STATS=<N>` | NUMA mirror | every N graphs: how thread time splits into compute, imbalance and barrier handoff, per op and per thread |
| `GGML_NUMA_GUARD_AUDIT=<N>` | NUMA mirror | every N graphs: reads of each node's weight copy outside the rows that node owns, sampled by tensor, node, token bucket and op (unowned pages made inaccessible; `GGML_NUMA_GUARD_AUDIT_TENSORS=all` adds MoE experts). Not with `--numa shard` |
| `GGML_NUMA_BARRIER_TRACE=<N>` | NUMA mirror | with barrier stats: every N-th graph traced per barrier, keyed by op, shape, K, weight type and fused matmul call; completion time, exit and arrival spread, mean / max work, and the exact latest worker |
| `LLAMA_PHASE_STATS=<N>` | general | every N decodes: wall time per decode cycle split into graph build, compute, thread wake-up, sampling, state restore and MTP draft, with sub-phases for restore and sampling; `=req` reports one window per server request, aligned with the server's own token and decode counts |
| `GGML_OP_BYTES=<N>` | general | every N graphs: time per op category and logical weight throughput (GB/s), separately for main, MTP and prompt-processing graphs |
| `GGML_GRAPH_STATS=1` | general | once per graph size: op counts and the most frequent consecutive op pairs (fusion candidates) |
| `llama-kbench` | general | the model's matmul shapes and quant types with weights in DRAM or in cache, 1–4 tokens per op; `--numa-mirror` runs it as the server does (per-node copies, placement checked), `--model` takes the shapes and types from a GGUF, `--cpu-orders` repeats each case with other worker-to-CPU orders on the same buffers |

## Benchmarks

**Setup (all sections):** Dell PowerEdge R650xs, 2× Xeon Gold 6326, VMware ESXi VM with 24 vCPU /
64 GB in 2 vNUMA nodes (12 vCPU each); Docker container pinned with `--cpuset-cpus 0-23
--cpuset-mems 0,1 --cap-add SYS_NICE`. Model: Qwen3.6-35B-A3B Q4_K_M (20.2 GiB) with MTP
speculative decoding (`--spec-type mtp:n_max=N,p_min=0.75`), `llama-server -np 1 -rtr`.

Each section uses its own method (prompts, temperature, length), so absolute tok/s should only be
compared within a section.

### Mirror

**Responsible:** the NUMA mirror itself, plus this fork's coverage of newer code paths (mirrored
`-mtprot` head), parallel KV/state replication, faster delta-net and shared small-batch
activation quantization, node-local MTP checkpoints and the sampling fast path. The split-K
attention and rollback changes are merged upstream, so the upstream rows include them too.

**Method:** generation tok/s, median of 9 samples (3 prompts × 3 runs, 256
tokens, temperature 0.7, `-c 8192`) per MTP draft length; draft acceptance 84–88% throughout.
Upstream ik_llama.cpp main (e7742f52) and this fork synced to it (ff55ada7) were measured on
2026-12-02 with the same flags apart from the NUMA mode (`-cr`, `-rtr -mtprot iq4_xs -ub
1024`); the original `numa-mirror` branch earlier, on its July base.

| Configuration | draft 1 | draft 2 | draft 3 |
|---|---|---|---|
| upstream main, `--numa isolate`, 1 node, 12 threads | 35.41 | 37.19 | 38.44 |
| upstream main, `--numa distribute`, 24 threads | 31.45 | 33.65 | 34.86 |
| mikechambers84 `numa-mirror` (July base), 24 threads | 46.00 | 46.10 | 48.14 |
| this fork, `--numa mirror`, 24 threads | **57.96** | **60.28** | **62.25** |

Mirror gives 1.62–1.64× over a single node and 1.79–1.84× over `distribute`, which spreads
the threads over both nodes without copies and is 9–11% *slower* than one node. Against the
original `numa-mirror` branch (older base, measured earlier) it is 26–31% faster.

### Long context

**Responsible:** split-K attention for multi-token decode (first table) and its balanced chunk
count (second table).

These changes don't depend on `--numa mirror`: they apply to ik_llama.cpp in general for CPU
flash attention with GQA and multi-token decode (MTP or other speculative decoding). The numbers
below were measured in mirror mode.

**Split-K attention vs the previous path.** Method: `--numa mirror -mtprot iq4_xs -cr 0-23`, MTP
draft 2, `-c 65536`, 256 tokens generated, median of 3. Commit 6401d01a.

| Prompt tokens | Gen tok/s, split-K attention | Gen tok/s, previous path | Prompt tok/s |
|---|---|---|---|
| ~500 | 51.40 | 45.90 | 477 |
| ~3,000 | 49.59 | 45.29 | 479 |
| ~7,000 | 45.70 | 38.67 | 441 |
| ~14,000 | 44.79 | 26.70 | 377 |

**Balanced chunk count vs the previous one.** Method: same build (a38d4321), new and old
chunking (`IQK_FA_OLD_CHUNKS=1`) alternated, 2 rounds × 2 runs, MTP draft 3, temperature 0,
384 tokens generated, `-c 32768`; flash-attention time per call from `GGML_OP_BYTES`. The
summation order changes the text slightly, and with it MTP acceptance, so tok/s also reflects
acceptance (tokens per draft cycle shown); the attention time is the direct measure.

| Prompt tokens | Attention µs/call, new | old | Gen tok/s, new | old | Tokens/cycle, new | old |
|---|---|---|---|---|---|---|
| ~500 | **80** | 102 | 55.65 | 57.37 | 2.30 | 2.54 |
| ~3,000 | **204** | 247 | 54.15 | 53.53 | 2.35 | 2.48 |
| ~7,000 | **320** | 406 | 51.38 | 50.52 | 2.37 | 2.44 |
| ~14,000 | **679** | 729 | 47.56 | 45.98 | 2.38 | 2.41 |

### MTP rollback and sampling

**Responsible:** cheaper rollback after rejected MTP drafts and the sampling fast path (first
table); the sampling fast path with repetition penalties on (second table).

These changes don't depend on `--numa mirror` either: the rollback applies to recurrent models
(Qwen3.5 / Qwen3.6, Qwen3-Next) with MTP or speculative decoding and the state in CPU memory, the
sampling fast path to llama-server on any backend. The numbers below were measured in mirror mode.

**Method:** same build (9f695023), new and old code paths (`LLAMA_RESTORE_OWN_THREADS=1
LLAMA_SAMPLER_FAST=0`) alternated, 3 rounds × 2 runs, MTP draft 3, 1024 tokens generated,
`-c 16384`, phase timers on in both (about 2% overhead); one essay prompt at temperature 0 and
at temperature 0.7 / top_p 0.95 / seed 42. Outputs byte-identical between old and new.

| Sampling | Gen tok/s, new | old | Gain | State restore per rollback, new / old | Sampling per token, new / old |
|---|---|---|---|---|---|
| temperature 0 | **55.87** | 52.87 | +5.7% | 2.2 / 5.1 ms | 59 / 638 µs |
| temperature 0.7 | **53.58** | 51.42 | +4.2% | 2.2 / 5.2 ms | 124 / 493 µs |

**With repetition penalties.** Method: repeat 1.1, frequency 0.5, presence 1.5,
`repeat_last_n` 64; otherwise as above (3 rounds × 2 runs, MTP draft 3, 1024 tokens). Same build
(e820ffd8) with and without the fast path (`LLAMA_SAMPLER_FAST=0`) alternated; both penalize
only the recent tokens (in the full path, the approach of upstream #3001). Outputs byte-identical.

| Sampling | Gen tok/s, fast path | full path | Gain | Sampling per token, fast path / full path |
|---|---|---|---|---|
| temperature 0 | **50.23** | 49.09 | +2.3% | 71 / 669 µs |
| temperature 0.7 | **53.84** | 52.47 | +2.6% | 145 / 484 µs |

Every change is also checked by comparing `--numa mirror` with `--numa distribute` output at
temperature 0 (3 prompts × 2048 tokens, with and without MTP): identical.

---

# ik_llama.cpp: llama.cpp fork with better CPU performance

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)

## TL;DR

Fork of [llama.cpp](https://github.com/ggerganov/llama.cpp), started in June 2024 and last synced in August 2024. It adds SOTA quantization types and often better performance. Many inference features landed here first: MLA, quant repacking, fused delta-net (GDN in `llama.cpp`), tensor parallel, MTP, DFlash. As of late 2026 it has diverged substantially from upstream. See [Latest News](#latest-news) for recent changes and [Model Support](#model-support) / [Quantization](#quantization) for the full lists.

>[!IMPORTANT]
>If you are running hybrid CPU/GPU inference for MoE models with all or some experts left on the CPU, **do not use -rtr** unless you know what you are doing. The `-rtr` option causes all tensors left in RAM to be repacked to row-interleaved format while loading the model. As not all quantization types have a CUDA implementation, this will result in matrix multiplications with these tensors to be **always done on the CPU**, even when it would have been much better to offload the computation to the GPU, typically resulting in lower prompt processing speed. Most notably, k-quants (`Q2_K, Q3_K, Q4_K, Q5_K, Q6_K`) do not have CUDA row-interleaved implementation.

>[!NOTE]
>The only fully functional and performant compute backends are CPU (`AVX2` or better, `ARM_NEON` or better) and CUDA (Turing or newer; Pascal and Volta are functional, but some flash-attention steps fall back to the CPU, see [here](docs/pascal-volta.md) for details)
>Please do not enter issues related to ROCm, Vulkan, Metal, old Nvidia GPUs, `AVX` CPUs, etc. They will not get resolved unless you roll up your sleeves and help bring your favorite backend up to speed. With the current regular contributors this project simply does not have the bandwidth to work on all backends available in `llama.cpp`.
 
>[!IMPORTANT]
>Do not use quantized models from Unsloth that have `_XL` in their name. These are likely to not work with `ik_llama.cpp`.
>
>The above has caused some stir, so to clarify: the Unsloth `_XL` models that are likely to not work are those that contain `f16` tensors (which is never a good idea in the first place). All others are fine.

>[!NOTE]
>Some users have reported issues with graph parallel (a.k.a. split mode `graph`) and partial GPU offload (using `--cpu-moe` or `--n-cpu-moe` or tensor overrides). If you are using/want to use split mode graph and observe gibberish/incoherent responses, try adding `-cuda graphs=0` to your command line.

## Highlights

- Split mode `graph`: graph-parallel multi-GPU inference ([details](#features))
- MLA and FlashMLA on CPU and CUDA ([details](#flash-mla))
- IQK quantization: AVX-512 repacking, trellis and ternary types ([details](#quantization))
- Speculative decoding: MTP, DFlash and self-speculation ([details](#features))
- MoE: dynamic expert cache and on-demand tensor reload ([details](#features))
- Backends: CPU and CUDA, including multi-GPU CUDA quantization ([details](#features))

## Quickstart

### Prerequisites

```
git clone https://github.com/ikawrakow/ik_llama.cpp

cd ik_llama.cpp
```

On Debian/Ubuntu Linux, install the required packages (if using another Linux distro, you need to find the corresponding packages and adapt):

```
apt-get update && apt-get install build-essential git libcurl4-openssl-dev curl libgomp1 cmake
```

### Build for CPU

```
cmake -B build -DGGML_NATIVE=ON

cmake --build build --config Release -j$(nproc)
```

For AVX-512-capable CPUs (AMD Zen4 / Intel Sapphire Rapids+), see
[`docs/build.md`](docs/build.md) section "CPU build flags for AVX-512" for the
additional flags that activate the IQK quantized GEMM kernels (the
`HAVE_FANCY_SIMD` path). Without those flags, a vanilla `Release` build
silently falls back to the AVX2 path on this hardware.

### Build for GPU

Install Nvidia Drivers and [CUDA Toolkit](https://developer.nvidia.com/cuda/toolkit).

```
cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON

cmake --build build --config Release -j$(nproc)
```
### Windows build
For step-by-step instructions for a successful Windows build, see [docs/build.md](docs/build.md).

### Run

Download `.gguf` model files (e.g. [bartowski/Qwen_Qwen3-0.6B-IQ4_NL.gguf](https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF/blob/main/Qwen_Qwen3-0.6B-IQ4_NL.gguf)) to your favorite directory (e.g. `/my_local_files/gguf`).

Start the server with one of the commands (CPU or GPU):

```
./build/bin/llama-server --model /my_local_files/gguf/Qwen_Qwen3-0.6B-IQ4_NL.gguf --ctx-size 4096
```

```
./build/bin/llama-server --model /my_local_files/gguf/Qwen_Qwen3-0.6B-IQ4_NL.gguf --ctx-size 4096 -ngl 999
```

That's all! Open [http://127.0.0.1:8080](http://127.0.0.1:8080) in Browser and start chatting, or use the available API endpoints in your program/harness.

### Run in Docker or Podman

Pull one of the available images from `ghcr.io`. [View all tags](https://github.com/ikawrakow/ik_llama.cpp/pkgs/container/ik-llama-cpp/versions?filters%5Bversion_type%5D=tagged)

```bash
docker pull ghcr.io/ikawrakow/ik-llama-cpp:cpu-swap
docker pull ghcr.io/ikawrakow/ik-llama-cpp:cpu-server
docker pull ghcr.io/ikawrakow/ik-llama-cpp:cpu-full

docker pull ghcr.io/ikawrakow/ik-llama-cpp:cu12-swap
docker pull ghcr.io/ikawrakow/ik-llama-cpp:cu12-server
docker pull ghcr.io/ikawrakow/ik-llama-cpp:cu12-full

docker pull ghcr.io/ikawrakow/ik-llama-cpp:cu13-swap
docker pull ghcr.io/ikawrakow/ik-llama-cpp:cu13-server
docker pull ghcr.io/ikawrakow/ik-llama-cpp:cu13-full
```

Check [Step by step guide](./docker/README.md) for image customization and other details.

### [Common parameters and options](./docs/parameters.md)

## Latest News

_Last updated: 2026-11-17. Newest first. Older entries are in the sections below._

**Models**

- Step-5-Preview (dense text; sparse indexer, MTP, SWA-compress and vision pending) [PR 2914](https://github.com/ikawrakow/ik_llama.cpp/pull/2914)
- Raon-1 nano (3.1B dense hybrid: RDA + NoPE MLA + MTP) [PR 2903](https://github.com/ikawrakow/ik_llama.cpp/pull/2903)
- HY MT2-30B-A3B (Hunyuan V3 MoE, `hy_v3`) [PR 2900](https://github.com/ikawrakow/ik_llama.cpp/pull/2900)
- Ripple-65B Preview [PR 2852](https://github.com/ikawrakow/ik_llama.cpp/pull/2852)
- Xing4.0 [PR 2832](https://github.com/ikawrakow/ik_llama.cpp/pull/2832) [PR 2847](https://github.com/ikawrakow/ik_llama.cpp/pull/2847)
- GLM-OCR (text, MTP, vision) [PR 2814](https://github.com/ikawrakow/ik_llama.cpp/pull/2814)
- MiniMax-M3.1 conversion [PR 2793](https://github.com/ikawrakow/ik_llama.cpp/pull/2793)
- LFM3 (dense) [PR 2782](https://github.com/ikawrakow/ik_llama.cpp/pull/2782)
- Spark-X2.5 [PR 2770](https://github.com/ikawrakow/ik_llama.cpp/pull/2770)
- Raon-1 mini preview [PR 2759](https://github.com/ikawrakow/ik_llama.cpp/pull/2759)
- Flint MoE [PR 2725](https://github.com/ikawrakow/ik_llama.cpp/pull/2725)
- Maple (20B-A1B ternary MoE) [PR 2694](https://github.com/ikawrakow/ik_llama.cpp/pull/2694)
- DeepSeek-V4 / V4.1 [PR 2165](https://github.com/ikawrakow/ik_llama.cpp/pull/2165) [PR 2455](https://github.com/ikawrakow/ik_llama.cpp/pull/2455), vision [PR 2545](https://github.com/ikawrakow/ik_llama.cpp/pull/2545)
- Qwen-3.8-Flash-Next [PR 2365](https://github.com/ikawrakow/ik_llama.cpp/pull/2365)

**Quantization**

- Estimated imatrix: adds coupling for attention tensors; better PPL for dense models when combining estimated with computed imatrix [PR 2894](https://github.com/ikawrakow/ik_llama.cpp/pull/2894)
- CUDA Blackwell: native W4A4 NVFP4 on the FP4 tensor cores via `--nvfp4-precision` [PR 2868](https://github.com/ikawrakow/ik_llama.cpp/pull/2868)
- `NVFP4_KS` row-scale NVFP4 type, loads mainline/NVIDIA NVFP4 GGUFs [PR 2858](https://github.com/ikawrakow/ik_llama.cpp/pull/2858)
- `Q8_K_R16` / `Q8_0_R16` [PR 2764](https://github.com/ikawrakow/ik_llama.cpp/pull/2764) [PR 2765](https://github.com/ikawrakow/ik_llama.cpp/pull/2765)
- `Q8_0_R16` extended to `Q4_0`, `Q5_0`, `Q6_0`, `IQ4_NL` and `MXFP4` on AVX-512 [PR 2807](https://github.com/ikawrakow/ik_llama.cpp/pull/2807); faster `q8_k_r16` [PR 2813](https://github.com/ikawrakow/ik_llama.cpp/pull/2813)
- Gyro Trellis quants (`TQ2_T`, `TQK6`/`TQK7`, `TQP5`–`TQP7`) [PR 2812](https://github.com/ikawrakow/ik_llama.cpp/pull/2812)
- `Q2_0` 8-row repack (`Q2_0_R8`) [PR 2785](https://github.com/ikawrakow/ik_llama.cpp/pull/2785)
- `Q2_0`/`PQ2_0` CUDA offload [PR 2691](https://github.com/ikawrakow/ik_llama.cpp/pull/2691) [PR 2747](https://github.com/ikawrakow/ik_llama.cpp/pull/2747)

**Performance**

- CPU-resident experts: MoE combine runs on the CPU with `-ot 'ffn_.*_exps=CPU'`, cutting CPU→GPU copies ~9x [PR 2901](https://github.com/ikawrakow/ik_llama.cpp/pull/2901)
- CUDA: faster one-column BF16/F16 and NVFP4_KS mat-vec, helps quantized models keeping attention in BF16/F16 [PR 2892](https://github.com/ikawrakow/ik_llama.cpp/pull/2892)
- `deepseek41`: reuse selected rows [PR 2840](https://github.com/ikawrakow/ik_llama.cpp/pull/2840), fuse candidate pool block/position selection [PR 2819](https://github.com/ikawrakow/ik_llama.cpp/pull/2819)
- `raon`: MLA decode micro-optimizations [PR 2804](https://github.com/ikawrakow/ik_llama.cpp/pull/2804), shared expanded MLA prefill [PR 2799](https://github.com/ikawrakow/ik_llama.cpp/pull/2799)
- CUDA: MoE MMQ one block per row tile and expert [PR 2831](https://github.com/ikawrakow/ik_llama.cpp/pull/2831), Hadamard-aware CUDA graphs [PR 2824](https://github.com/ikawrakow/ik_llama.cpp/pull/2824), `qwen4exp` block scoring [PR 2809](https://github.com/ikawrakow/ik_llama.cpp/pull/2809)
- CPU: lower threading overhead [PR 2829](https://github.com/ikawrakow/ik_llama.cpp/pull/2829), fused scale→sigmoid→scale→FMA [PR 2823](https://github.com/ikawrakow/ik_llama.cpp/pull/2823) [PR 2805](https://github.com/ikawrakow/ik_llama.cpp/pull/2805), merged up/gate experts with Hadamard [PR 2822](https://github.com/ikawrakow/ik_llama.cpp/pull/2822), AVX-512 build options [PR 2818](https://github.com/ikawrakow/ik_llama.cpp/pull/2818)
- Sparse FA: `qwen4exp` QSA prefill [PR 2738](https://github.com/ikawrakow/ik_llama.cpp/pull/2738), `glm5next` DSA [PR 2723](https://github.com/ikawrakow/ik_llama.cpp/pull/2723), `DeepSeek-V4` compressed layers [PR 2714](https://github.com/ikawrakow/ik_llama.cpp/pull/2714)
- Long-context prefill: Qwen3.8-Flash-Next [PR 2757](https://github.com/ikawrakow/ik_llama.cpp/pull/2757) [PR 2751](https://github.com/ikawrakow/ik_llama.cpp/pull/2751), `deepseek41` SWA-bounded replay [PR 2743](https://github.com/ikawrakow/ik_llama.cpp/pull/2743)
- AVX-512: faster `KT` quants [PR 2724](https://github.com/ikawrakow/ik_llama.cpp/pull/2724), `IQ1_S`/`IQ1_M` token generation [PR 2705](https://github.com/ikawrakow/ik_llama.cpp/pull/2705)

**Features**

- MoE cache CPU share via `--moe-cache-cpu-share` [PR 2883](https://github.com/ikawrakow/ik_llama.cpp/pull/2883)
- Estimated imatrix from the model weights: `--estimate-imatrix`, `--analytical-imatrix FILE` [PR 2862](https://github.com/ikawrakow/ik_llama.cpp/pull/2862)
- `llama-bench`: common options and `-ncmoe` loader [PR 2841](https://github.com/ikawrakow/ik_llama.cpp/pull/2841)
- `qwen4exp`: GGUFs with merged weight pairs [PR 2816](https://github.com/ikawrakow/ik_llama.cpp/pull/2816)
- `ggml`: fused multiply-add (FMA) [PR 2794](https://github.com/ikawrakow/ik_llama.cpp/pull/2794)
- `minimax-m3`: BF16 indexer projections [PR 2792](https://github.com/ikawrakow/ik_llama.cpp/pull/2792)
- `minimax-m3`: CPU MSA behind `--dsa` [PR 2790](https://github.com/ikawrakow/ik_llama.cpp/pull/2790)
- Server: per-device memory on `/memory` and `/metrics` [PR 2776](https://github.com/ikawrakow/ik_llama.cpp/pull/2776)
- Tokenizer: NFC normalization via `tokenizer.ggml.normalizer.nfc` [PR 2735](https://github.com/ikawrakow/ik_llama.cpp/pull/2735)
- `-cuda max-graphs=N` [PR 2715](https://github.com/ikawrakow/ik_llama.cpp/pull/2715)
- Dynamic MoE expert cache [PR 2644](https://github.com/ikawrakow/ik_llama.cpp/pull/2644)

**Fixes**

- `llama-quantize`: NVFP4_KS conversions now keep the input `.input_scale` tensors, so converted files run W4A4 under `--nvfp4-precision auto` like the original; files converted earlier must be converted again from the source model [PR 2891](https://github.com/ikawrakow/ik_llama.cpp/pull/2891)
- Server: correct context-checkpoint positions, skip the KV scan until a checkpoint is due [PR 2870](https://github.com/ikawrakow/ik_llama.cpp/pull/2870)
- `IQ4_KSS`: pruning during quantization [PR 2834](https://github.com/ikawrakow/ik_llama.cpp/pull/2834)
- Server: EOG tokens with `--special` [PR 2828](https://github.com/ikawrakow/ik_llama.cpp/pull/2828), duplicate tokens when restoring checkpoints [PR 2827](https://github.com/ikawrakow/ik_llama.cpp/pull/2827), truncated content on tool-call prefixes [PR 2811](https://github.com/ikawrakow/ik_llama.cpp/pull/2811), banned strings with speculative decoding for recurrent models [PR 2772](https://github.com/ikawrakow/ik_llama.cpp/pull/2772), held-back stop strings and partial UTF-8 in chat streams [PR 2802](https://github.com/ikawrakow/ik_llama.cpp/pull/2802)
- CUDA: `TQ` quants looping in GEMV [PR 2821](https://github.com/ikawrakow/ik_llama.cpp/pull/2821), overlapping logits in top-k MoE fusion [PR 2780](https://github.com/ikawrakow/ik_llama.cpp/pull/2780), `IQ1_S_R4`/`IQ1_M_R4` correctness [PR 2708](https://github.com/ikawrakow/ik_llama.cpp/pull/2708), double-counted KV block in MMA FA [PR 2698](https://github.com/ikawrakow/ik_llama.cpp/pull/2698)
- `-sm graph`: abort with Cohere partial drop and uneven splits [PR 2775](https://github.com/ikawrakow/ik_llama.cpp/pull/2775); `-sm attn`: assert for Flint and Qwen3-MoE [PR 2744](https://github.com/ikawrakow/ik_llama.cpp/pull/2744)
- `IQ5_KS_R16`: AVX-512+VNNI GEMM [PR 2731](https://github.com/ikawrakow/ik_llama.cpp/pull/2731)

## Model Support

Newest first.

- Step-5-Preview dense text [PR 2914](https://github.com/ikawrakow/ik_llama.cpp/pull/2914)
- Raon-1 nano (3.1B dense hybrid: RDA + NoPE MLA + MTP) [PR 2903](https://github.com/ikawrakow/ik_llama.cpp/pull/2903)
- HY MT2-30B-A3B (Hunyuan V3 MoE, `hy_v3`) [PR 2900](https://github.com/ikawrakow/ik_llama.cpp/pull/2900)
- Ripple-65B Preview [PR 2852](https://github.com/ikawrakow/ik_llama.cpp/pull/2852)
- Xing4.0 [PR 2832](https://github.com/ikawrakow/ik_llama.cpp/pull/2832) [PR 2847](https://github.com/ikawrakow/ik_llama.cpp/pull/2847)
- GLM-OCR (text, MTP, vision) [PR 2814](https://github.com/ikawrakow/ik_llama.cpp/pull/2814)
- MiniMax-M3.1 conversion [PR 2793](https://github.com/ikawrakow/ik_llama.cpp/pull/2793)
- LFM3 (dense) [PR 2782](https://github.com/ikawrakow/ik_llama.cpp/pull/2782)
- Spark-X2.5 [PR 2770](https://github.com/ikawrakow/ik_llama.cpp/pull/2770)
- Raon-1 mini preview [PR 2759](https://github.com/ikawrakow/ik_llama.cpp/pull/2759)
- Flint [PR 2725](https://github.com/ikawrakow/ik_llama.cpp/pull/2725)
- Maple (20B-A1B ternary MoE) [PR 2694](https://github.com/ikawrakow/ik_llama.cpp/pull/2694)
- Ling-3.0 [PR 2295](https://github.com/ikawrakow/ik_llama.cpp/pull/2295), with vision [PR 2609](https://github.com/ikawrakow/ik_llama.cpp/pull/2609)
- Nanbeige 4.2 [PR 2590](https://github.com/ikawrakow/ik_llama.cpp/pull/2590)
- Ternary Bonsai 2 / Prism ternary (`PQ2_0`/`PTQ1_0`) [PR 2550](https://github.com/ikawrakow/ik_llama.cpp/pull/2550)
- DeepSeek-V4.1 [PR 2455](https://github.com/ikawrakow/ik_llama.cpp/pull/2455), with vision [PR 2545](https://github.com/ikawrakow/ik_llama.cpp/pull/2545)
- LFM2.5 [PR 2382](https://github.com/ikawrakow/ik_llama.cpp/pull/2382) and LFM2-MoE [PR 2530](https://github.com/ikawrakow/ik_llama.cpp/pull/2530)
- K2-Horizon [PR 2435](https://github.com/ikawrakow/ik_llama.cpp/pull/2435) and [PR 2466](https://github.com/ikawrakow/ik_llama.cpp/pull/2466)
- MiniCPM5 [PR 2447](https://github.com/ikawrakow/ik_llama.cpp/pull/2447)
- DeepSeek-V4-Flash-Vision-Exp [PR 2431](https://github.com/ikawrakow/ik_llama.cpp/pull/2431)
- GLM-5.3-Flash [PR 2376](https://github.com/ikawrakow/ik_llama.cpp/pull/2376)
- Qwen-3.8-Flash-Next [PR 2365](https://github.com/ikawrakow/ik_llama.cpp/pull/2365)
- DSpark [PR 2304](https://github.com/ikawrakow/ik_llama.cpp/pull/2304)
- Muse-Glimmer [PR 2293](https://github.com/ikawrakow/ik_llama.cpp/pull/2293)
- DeepSeek-V4 [PR 2165](https://github.com/ikawrakow/ik_llama.cpp/pull/2165)
- Laguna XS 2.1 (DFlash draft) [PR 2124](https://github.com/ikawrakow/ik_llama.cpp/pull/2124)
- OpenPangu [PR 2065](https://github.com/ikawrakow/ik_llama.cpp/pull/2065)
- Laguna M.1 [PR 2003](https://github.com/ikawrakow/ik_llama.cpp/pull/2003)
- MiniMax-M3 [PR 1963](https://github.com/ikawrakow/ik_llama.cpp/pull/1963), with vision [PR 2086](https://github.com/ikawrakow/ik_llama.cpp/pull/2086)
- Cohere2-MoE North Mini Code [PR 1945](https://github.com/ikawrakow/ik_llama.cpp/pull/1945)
- JetBrains Mellum2 [PR 1919](https://github.com/ikawrakow/ik_llama.cpp/pull/1919)
- Poolside Laguna XS.2 [PR 1911](https://github.com/ikawrakow/ik_llama.cpp/pull/1911)
- Mimo-2.5 [PR 1723](https://github.com/ikawrakow/ik_llama.cpp/pull/1723)
- Gemma4 [PR 1581](https://github.com/ikawrakow/ik_llama.cpp/pull/1581), including assistant
- Gemma4 unified vision/audio projectors (`gemma4uv`, `gemma4ua`, incl. audio input via `llama-mtmd-cli`/`llama-server`) [PR 2896](https://github.com/ikawrakow/ik_llama.cpp/pull/2896)
- Bonsai 1-bit [PR 1570](https://github.com/ikawrakow/ik_llama.cpp/pull/1570)
- Mistral 4 [PR 1450](https://github.com/ikawrakow/ik_llama.cpp/pull/1450)
- Qwen3.5-MoE [PR 1288](https://github.com/ikawrakow/ik_llama.cpp/pull/1288) and dense Qwen-3.5 [PR 1326](https://github.com/ikawrakow/ik_llama.cpp/pull/1326)
- GLM-5 [PR 1268](https://github.com/ikawrakow/ik_llama.cpp/pull/1268)
- Qwen3-Next [PR 1266](https://github.com/ikawrakow/ik_llama.cpp/pull/1266)
- Step-3.5-Flash [PR 1231](https://github.com/ikawrakow/ik_llama.cpp/pull/1231)
- Seed-OSS [PR 1218](https://github.com/ikawrakow/ik_llama.cpp/pull/1218)
- GLM-4.7-Flash [PR 1168](https://github.com/ikawrakow/ik_llama.cpp/pull/1168)
- Mimo-V2-Flash [PR 1096](https://github.com/ikawrakow/ik_llama.cpp/pull/1096)
- ministral3 [PR 1030](https://github.com/ikawrakow/ik_llama.cpp/pull/1030)
- GigaChat3 [PR 995](https://github.com/ikawrakow/ik_llama.cpp/pull/995)
- SmolLM3 [PR 934](https://github.com/ikawrakow/ik_llama.cpp/pull/934)
- Qwen3-VL [PR 883](https://github.com/ikawrakow/ik_llama.cpp/pull/883)
- Ling/Ring (Bailing-MoE2) [PR 833](https://github.com/ikawrakow/ik_llama.cpp/pull/833)
- grok-2 [PR 782](https://github.com/ikawrakow/ik_llama.cpp/pull/782)
- Ernie 4.5 MOE and 0.3B [PR 759](https://github.com/ikawrakow/ik_llama.cpp/pull/759)
- GLM-4.5 [PR 668](https://github.com/ikawrakow/ik_llama.cpp/pull/668) (4.5/4.6/4.7/AIR)
- Kimi-2 [PR 609](https://github.com/ikawrakow/ik_llama.cpp/pull/609)
- dots.llm1 [PR 573](https://github.com/ikawrakow/ik_llama.cpp/pull/573)
- Hunyuan [PR 565](https://github.com/ikawrakow/ik_llama.cpp/pull/565)
- LLaMA-3-Nemotron [PR 377](https://github.com/ikawrakow/ik_llama.cpp/pull/377)
- Qwen3 [PR 355](https://github.com/ikawrakow/ik_llama.cpp/pull/355)
- GLM-4 [PR 344](https://github.com/ikawrakow/ik_llama.cpp/pull/344)
- Command-A [PR 341](https://github.com/ikawrakow/ik_llama.cpp/pull/341) and Cohere2 [PR 341](https://github.com/ikawrakow/ik_llama.cpp/pull/341)
- bitnet-b1.58-2B-4T [PR 337](https://github.com/ikawrakow/ik_llama.cpp/pull/337)
- LLaMA-4 [PR 321](https://github.com/ikawrakow/ik_llama.cpp/pull/321)
- Gemma3 [PR 276](https://github.com/ikawrakow/ik_llama.cpp/pull/276)
- DeepSeek-V3 [PR 176](https://github.com/ikawrakow/ik_llama.cpp/pull/176)
- Granite / GraniteMoE [PR 102](https://github.com/ikawrakow/ik_llama.cpp/pull/102)

## Quantization

#### Quantization additions

##### Trellis quants (`IQ1_KT`, `IQ2_KT`, `IQ3_KT`, `IQ4_KT`)

Information and the original CUDA implementation in [PR 113](https://github.com/ikawrakow/ik_llama.cpp/pull/113). Additional implementations: Metal [PR 475](https://github.com/ikawrakow/ik_llama.cpp/pull/475), Neon [PR 471](https://github.com/ikawrakow/ik_llama.cpp/pull/471), CPU [PR 441](https://github.com/ikawrakow/ik_llama.cpp/pull/441). `IQ1_KT` was added more recently in [PR 616](https://github.com/ikawrakow/ik_llama.cpp/pull/616). These use an integer-based trellis that keeps CPU performance reasonable; see [PR 529](https://github.com/ikawrakow/ik_llama.cpp/pull/529) and the PRs quoted there.

Gyro Trellis quants (`TQ2_T`, `TQK6`/`TQK7`, `TQP5`–`TQP7`) [PR 2812](https://github.com/ikawrakow/ik_llama.cpp/pull/2812)

##### IQK quants

Information can be found in [Discussion 8](https://github.com/ikawrakow/ik_llama.cpp/discussions/8).

Initial implementations (Zen4, AVX2, NEON): `IQ5_KS_R4` [PR 426](https://github.com/ikawrakow/ik_llama.cpp/pull/426), `IQ5_KS` [PR 422](https://github.com/ikawrakow/ik_llama.cpp/pull/422), `IQ4_KS_R4` [PR 150](https://github.com/ikawrakow/ik_llama.cpp/pull/150), `IQ5_K_R4` [PR 149](https://github.com/ikawrakow/ik_llama.cpp/pull/149), `IQ2_K_R4` [PR 146](https://github.com/ikawrakow/ik_llama.cpp/pull/146), `IQ3_K_R4` [PR 145](https://github.com/ikawrakow/ik_llama.cpp/pull/145), `IQ4_K_R4` [PR 138](https://github.com/ikawrakow/ik_llama.cpp/pull/138), `IQ4_KSS` [PR 89](https://github.com/ikawrakow/ik_llama.cpp/pull/89), `IQ2_KS` [PR 85](https://github.com/ikawrakow/ik_llama.cpp/pull/85), `IQ4_KS` [PR 83](https://github.com/ikawrakow/ik_llama.cpp/pull/83), `IQ6_K` [PR 14](https://github.com/ikawrakow/ik_llama.cpp/pull/14), `IQ2_K, IQ3_K and IQ5_K` [PR 7](https://github.com/ikawrakow/ik_llama.cpp/pull/7), `IQ4_K` [PR 6](https://github.com/ikawrakow/ik_llama.cpp/pull/6)

Cuda implementations:  `IQ4_KS_R4` and `IQ5_KS_R4` [PR 493](https://github.com/ikawrakow/ik_llama.cpp/pull/493), `IQ1_S_R4` [PR 492](https://github.com/ikawrakow/ik_llama.cpp/pull/492), `IQ1_M_R4` [PR 494](https://github.com/ikawrakow/ik_llama.cpp/pull/494). `IQ4_KS_R4` and `IQ5_KS_R4` [PR 462](https://github.com/ikawrakow/ik_llama.cpp/pull/462), `IQ2_K_R4`, `IQ3_K_R4`, `IQ4_K_R4`, `IQ5_K_R4` [PR 461](https://github.com/ikawrakow/ik_llama.cpp/pull/461), `IQ4_K, IQ5_K, IQ6_K` [PR 417](https://github.com/ikawrakow/ik_llama.cpp/pull/417), `IQ2_KS, IQ2_K, IQ3_K` [PR 418](https://github.com/ikawrakow/ik_llama.cpp/pull/418)

`IQ2_KL` is a more recent addition in [PR 602](https://github.com/ikawrakow/ik_llama.cpp/pull/602)

`IQ4_KS_R16` 16-row interleaved `IQ4_KS` [PR 2480](https://github.com/ikawrakow/ik_llama.cpp/pull/2480), [PR 2526](https://github.com/ikawrakow/ik_llama.cpp/pull/2526), [PR 2586](https://github.com/ikawrakow/ik_llama.cpp/pull/2586)

`IQ3_KS_R16` 16-row interleaved `IQ3_KS` [PR 2622](https://github.com/ikawrakow/ik_llama.cpp/pull/2622)

`IQ5_KS_R16` 16-row interleaved `IQ5_KS` [PR 2703](https://github.com/ikawrakow/ik_llama.cpp/pull/2703)

`Q8_K_R16` (`q8_k_r16`) 16-row interleaved 8-bit type suited for AVX-512, plus the internal `Q8_0_R16` conversion target [PR 2764](https://github.com/ikawrakow/ik_llama.cpp/pull/2764) [PR 2765](https://github.com/ikawrakow/ik_llama.cpp/pull/2765). `Q8_0_R16` is now also used for `Q4_0`, `Q5_0`, `Q6_0`, `IQ4_NL` and `MXFP4` on AVX-512, with cheaper setup, and `q8_k_r16` conversion is faster [PR 2807](https://github.com/ikawrakow/ik_llama.cpp/pull/2807) [PR 2813](https://github.com/ikawrakow/ik_llama.cpp/pull/2813)

##### Bitnet, Bonsai, Ternary

`IQ1_BN`, `IQ2_BN` [PR 44](https://github.com/ikawrakow/ik_llama.cpp/pull/44)

`Q1_0_G128_R8` [PR 2541](https://github.com/ikawrakow/ik_llama.cpp/pull/2541)

`Q2_0` [PR 2659](https://github.com/ikawrakow/ik_llama.cpp/pull/2659) and 8-row repacked `Q2_0_R8` [PR 2785](https://github.com/ikawrakow/ik_llama.cpp/pull/2785)

`PQ2_0` / `PTQ1_0` (Prism ternary) and 8-row interleaved `PQ2_0_R8` / `PTQ1_0_R8` [PR 2550](https://github.com/ikawrakow/ik_llama.cpp/pull/2550) [PR 2691](https://github.com/ikawrakow/ik_llama.cpp/pull/2691)

Cuda implementations: `Q2_0` and `PQ2_0` [PR 2691](https://github.com/ikawrakow/ik_llama.cpp/pull/2691) [PR 2747](https://github.com/ikawrakow/ik_llama.cpp/pull/2747) (recommended for GPU offload). `PTQ1_0` and the `_R8` variants are currently CPU-only (recommended for CPU with `-rtr`).

Upstream/mainline ternary GGUFs (`TQ1_0`, `TQ2_0`) are supported through the lossless conversion script `scripts/repack_ternary_to_prism.py` (added with Maple in [PR 2694](https://github.com/ikawrakow/ik_llama.cpp/pull/2694)): it repacks `TQ1_0` → `PTQ1_0` and `TQ2_0` → `PQ2_0` (QK 256 → 128) without re-quantisation, so decoded values are bit-for-bit identical. Usage: `python3 scripts/repack_ternary_to_prism.py input.gguf output.gguf`.

##### Hadamard transforms for K-cache

CPU [PR 1033](https://github.com/ikawrakow/ik_llama.cpp/pull/1033) and CUDA [PR 1034](https://github.com/ikawrakow/ik_llama.cpp/pull/1034)

##### Hadamard transforms for V-cache

[PR 1527](https://github.com/ikawrakow/ik_llama.cpp/pull/1527)

##### MXFP4 as used in gpt-oss models

Implemented for Zen4, AVX2, ARM_NEON, Metal, CUDA [PR 682](https://github.com/ikawrakow/ik_llama.cpp/pull/682) 

`NVFP4_KS` NVFP4 with a row scale: mainline's 36-byte blocks (E2M1 values, UE4M3 block scales) with the FP32 tensor scale kept as a row scale, as for `IQ4_KS` [PR 2858](https://github.com/ikawrakow/ik_llama.cpp/pull/2858). Mainline NVFP4 GGUFs (type 40, incl. NVIDIA's NVFP4 checkpoints) load directly: `.scale` values become row scales, `.input_scale` tensors are dropped (activations stay int8), and converted tensors are read into memory instead of mmapped. Converting with `llama-quantize --allow-requantize --pure --output-tensor-type bf16 --token-embedding-type bf16` gives a bit-identical, mmap-able `NVFP4_KS` file. CPU (AVX2, AVX-512, NEON) and CUDA (MMVQ, MMQ, MoE); on CUDA the MMQ tile loader converts pairs of 16-value blocks into 32-value int8 blocks, bringing prefill to ~98% of `Q4_0`/`IQ4_KS`.

#### Quantization improvements

* `IQ1_M` [PR 327](https://github.com/ikawrakow/ik_llama.cpp/pull/327), `IQ2_XS` [PR 312](https://github.com/ikawrakow/ik_llama.cpp/pull/312), `Q2_K, Q4_K, Q5_K, Q4_1, Q5_1` [PR 302](https://github.com/ikawrakow/ik_llama.cpp/pull/302), `Q4_0, Q5_0, Q6_0, Q3_K, Q6_K, IQ4_XS, IQ4_NL` [PR 295](https://github.com/ikawrakow/ik_llama.cpp/pull/295)
* Low perplexity `Q4_0` KV cache [PR 1547](https://github.com/ikawrakow/ik_llama.cpp/pull/1547) [PR 1556](https://github.com/ikawrakow/ik_llama.cpp/pull/1556)
* MTP: option to use re-quantized output tensor `--mtp-requantize-output-tensor new_type` [PR 1809](https://github.com/ikawrakow/ik_llama.cpp/pull/1809)

#### Quantization performance improvements 

* CUDA Blackwell: MXFP4 via the native W4A4 FP4 kernels (`--nvfp4-precision w4a4`) [PR 2880](https://github.com/ikawrakow/ik_llama.cpp/pull/2880)
* CUDA Blackwell (`sm_120`/`sm_121`): native W4A4 NVFP4 MMQ and MMQ-ID; activations are quantized to NVFP4 and multiplied on the FP4 tensor cores, roughly doubling prefill over the int8 path (`--nvfp4-precision`) [PR 2868](https://github.com/ikawrakow/ik_llama.cpp/pull/2868)
* Much faster CPU prompt processing for all non-interleaved quants. Initial idea in [PR 515](https://github.com/ikawrakow/ik_llama.cpp/pull/515) and [PR 531](https://github.com/ikawrakow/ik_llama.cpp/pull/531), with many follow up PRs to apply to all quantization types for the 3 supported CPU platforms.
* All quantization types now have quantized matrix multiplication CUDA kernels, see [PR 557](https://github.com/ikawrakow/ik_llama.cpp/pull/557) and several others
* Faster CPU prompt processing for Trellis quants and MoE models. [PR 488](https://github.com/ikawrakow/ik_llama.cpp/pull/488)
* Trellis quants: faster CPU prompt processing [PR 482](https://github.com/ikawrakow/ik_llama.cpp/pull/482).
* Minor (~2%) `iq2_ks` TG performance improvement on CUDA [PR 468](https://github.com/ikawrakow/ik_llama.cpp/pull/468)
* Faster `IQ3_KT` and `IQ4_KT` [PR 453](https://github.com/ikawrakow/ik_llama.cpp/pull/453)
* Zen4: Faster PP for `IQ2_KS, IQ4_KS, IQ5_KS` [PR 428](https://github.com/ikawrakow/ik_llama.cpp/pull/428)
* Fast GEMM/GEMV for `IQ1_S` [PR 212](https://github.com/ikawrakow/ik_llama.cpp/pull/212)
* AVX-VNNI optimizations [PR 1446](https://github.com/ikawrakow/ik_llama.cpp/pull/1446) [PR 1455](https://github.com/ikawrakow/ik_llama.cpp/pull/1455) [PR 1467](https://github.com/ikawrakow/ik_llama.cpp/pull/1467) [PR 1474](https://github.com/ikawrakow/ik_llama.cpp/pull/1474) [PR 1482](https://github.com/ikawrakow/ik_llama.cpp/pull/1482)

## Features

* Estimated imatrix from the model weights: `--estimate-imatrix`, `--analytical-imatrix FILE` [PR 2862](https://github.com/ikawrakow/ik_llama.cpp/pull/2862)
* New split mode "graph" for multi GPU setups [PR 1022](https://github.com/ikawrakow/ik_llama.cpp/pull/1022)
* Fused delta-net for Qwen3-Next and Qwen3.5-MoE [PR 1315](https://github.com/ikawrakow/ik_llama.cpp/pull/1315) [PR 1333](https://github.com/ikawrakow/ik_llama.cpp/pull/1333) [PR 1362](https://github.com/ikawrakow/ik_llama.cpp/pull/1362) [PR 1373](https://github.com/ikawrakow/ik_llama.cpp/pull/1373)
* Hadamard transforms for K-cache and V-cache [PR 1033](https://github.com/ikawrakow/ik_llama.cpp/pull/1033) [PR 1034](https://github.com/ikawrakow/ik_llama.cpp/pull/1034) [PR 1527](https://github.com/ikawrakow/ik_llama.cpp/pull/1527)
* Auto-fit offloaded tensors to available VRAM (MoE and dense models) [PR 1501](https://github.com/ikawrakow/ik_llama.cpp/pull/1501) [PR 1504](https://github.com/ikawrakow/ik_llama.cpp/pull/1504), allows per GPU fit margin [PR 1872](https://github.com/ikawrakow/ik_llama.cpp/pull/1872)
* Checkpoints for recurrent models [PR 1310](https://github.com/ikawrakow/ik_llama.cpp/pull/1310) [PR 1398](https://github.com/ikawrakow/ik_llama.cpp/pull/1398)
* MTP decoding support for popular models like GLM-4.x MoE [1270](https://github.com/ikawrakow/ik_llama.cpp/pull/1270), GLM-5.3/glm5next [2548](https://github.com/ikawrakow/ik_llama.cpp/pull/2548), Qwen 3.5/3.6 [1698](https://github.com/ikawrakow/ik_llama.cpp/pull/1698) [1745](https://github.com/ikawrakow/ik_llama.cpp/pull/1745), Gemma 4 [1744](https://github.com/ikawrakow/ik_llama.cpp/pull/1744), GLM 5 [1890](https://github.com/ikawrakow/ik_llama.cpp/pull/1890), Step 3.7 [2250](https://github.com/ikawrakow/ik_llama.cpp/pull/2250), Qwen 3.8 [2369](https://github.com/ikawrakow/ik_llama.cpp/pull/2369) (incl. standalone MTP heads via `-md`)
* Self speculative decoding, ngram [PR 1261](https://github.com/ikawrakow/ik_llama.cpp/pull/1261), suffix [PR 1646](https://github.com/ikawrakow/ik_llama.cpp/pull/1646)
* DFlash initial support [PR 1970](https://github.com/ikawrakow/ik_llama.cpp/pull/1970)
* DFlash 2 support for models like GLM-5.3-Flash and Qwen3.8-Flash-Next [PR 2761](https://github.com/ikawrakow/ik_llama.cpp/pull/2761), Raon-1 mini preview
* DSpark initial support [PR 2280](https://github.com/ikawrakow/ik_llama.cpp/pull/2280)
* Nemotron-H / Nemotron-H-MoE (Mamba-2 + NoPE attention + relu^2 MoE) [PR 2850](https://github.com/ikawrakow/ik_llama.cpp/pull/2850),
  incl. Nemotron 3.5 Bolt 74B-A9B; one sequence per context for the Mamba-2 path
* GLM-DSA architecture indexer cache
* GLM-5.2 vision hack [PR 2283](https://github.com/ikawrakow/ik_llama.cpp/pull/2283)
* String ban function for all completions [PR 1185](https://github.com/ikawrakow/ik_llama.cpp/pull/1185) [PR 1243](https://github.com/ikawrakow/ik_llama.cpp/pull/1243)
* Expiring Logit Bias [PR 1731](https://github.com/ikawrakow/ik_llama.cpp/pull/1731)
* OpenAI `/v1/responses` API endpoint [PR 1184](https://github.com/ikawrakow/ik_llama.cpp/pull/1184)
* OpenAI `/v1/systemone` endpoint for decision models (lev, OpenJev, nimble) [PR 2592](https://github.com/ikawrakow/ik_llama.cpp/pull/2592)
* Function call support [PR 628](https://github.com/ikawrakow/ik_llama.cpp/pull/628)
* jinja template support [PR 677](https://github.com/ikawrakow/ik_llama.cpp/pull/677)
* Webui: New Features for Conversations, Settings, and Chat Messages [PR 618](https://github.com/ikawrakow/ik_llama.cpp/pull/618), MCP [PR 1904](https://github.com/ikawrakow/ik_llama.cpp/pull/1904)
* On-demand tensor reload [PR 1989](https://github.com/ikawrakow/ik_llama.cpp/pull/1989)
* Dynamic MoE expert cache [PR 2644](https://github.com/ikawrakow/ik_llama.cpp/pull/2644), ClassLRU policy via `--moe-cache-policy` [PR 2861](https://github.com/ikawrakow/ik_llama.cpp/pull/2861), CPU share for cache misses with `--moe-cache-cpu-share` [PR 2883](https://github.com/ikawrakow/ik_llama.cpp/pull/2883)
* Multi-GPU CUDA quantization [PR 2674](https://github.com/ikawrakow/ik_llama.cpp/pull/2674), with on-GPU encoding for more quantization types [PR 2671](https://github.com/ikawrakow/ik_llama.cpp/pull/2671) [PR 2682](https://github.com/ikawrakow/ik_llama.cpp/pull/2682)
* `-cuda max-graphs=N` [PR 2715](https://github.com/ikawrakow/ik_llama.cpp/pull/2715)
* Unicode NFC normalization for BPE tokenizers that declare `tokenizer.ggml.normalizer.nfc` [PR 2735](https://github.com/ikawrakow/ik_llama.cpp/pull/2735)
* Per-device memory usage reported on `/memory` and `/metrics` [PR 2776](https://github.com/ikawrakow/ik_llama.cpp/pull/2776)
* Fused-multiply-add (FMA) op in `ggml` [PR 2794](https://github.com/ikawrakow/ik_llama.cpp/pull/2794)
* Load GGUFs with merged weight pairs (upstream `Qwen3.8-Flash-Next` converter output, also `mimo2` QKV unmerge): the halves are row views of the merged tensor, `llama-quantize` finds imatrix data under the first half, `-rtr` leaves view tensors unrepacked, and a hot-swap that changes a merged weight type is refused [PR 2816](https://github.com/ikawrakow/ik_llama.cpp/pull/2816)
* Dynamic control vector management endpoints [PR 1223](https://github.com/ikawrakow/ik_llama.cpp/pull/1223)
* Legacy quants conversion schemes in `convert_hf_to_gguf.py` [PR 449](https://github.com/ikawrakow/ik_llama.cpp/pull/449), `Q6_0` in [PR 483](https://github.com/ikawrakow/ik_llama.cpp/pull/483)
* Adaptive-P Sampler [PR 1100](https://github.com/ikawrakow/ik_llama.cpp/pull/1100) implemented as designed by it's author; supported on Webui
* Multi-modal Vision support in `llama-mtmd-cli` [PR 798](https://github.com/ikawrakow/ik_llama.cpp/pull/798) and in `llama-server` [PR 901](https://github.com/ikawrakow/ik_llama.cpp/pull/901)
* mikupad as an alternative WebUI [PR 558](https://github.com/ikawrakow/ik_llama.cpp/pull/558)
* June 8 2025: Webui updated (legacy still available when `--path ./examples/server/public_legacy` is passed) [PR 481](https://github.com/ikawrakow/ik_llama.cpp/pull/481)
* June 8 2025: RPC improvements [PR 480](https://github.com/ikawrakow/ik_llama.cpp/pull/480)
* June 7 2025: Add an endpoint that lists all the saved prompt caches to server [PR 502](https://github.com/ikawrakow/ik_llama.cpp/pull/502)
* June 6 2025: Make prompt cache saving and restoring MLA aware [PR 497](https://github.com/ikawrakow/ik_llama.cpp/pull/497)
* June 3 2025: Added samplers, XTC [PR 486](https://github.com/ikawrakow/ik_llama.cpp/pull/486), top-n σ [PR 489](https://github.com/ikawrakow/ik_llama.cpp/pull/489).
* May 22 2025: Refactor `iqk_mul_mat.cpp` which speeds up compilation time significantly. [PR 435](https://github.com/ikawrakow/ik_llama.cpp/pull/435)
* May 17 2025: Option to enable or disable the CPU FA kernels [PR 429](https://github.com/ikawrakow/ik_llama.cpp/pull/429).
* May 12 2025: User can now control if/which operations with tensors held in RAM are offloaded to the GPU. See [PR 405](https://github.com/ikawrakow/ik_llama.cpp/pull/405) 
* May 12 2025: Compatibility issues with mainline `llama.cpp` GGUFs for DeepSeek models with MLA enabled were resolved in [PR 394](https://github.com/ikawrakow/ik_llama.cpp/pull/394). The lower prompt processing performance resulting from using `llama.cpp`-style MLA GGUFs was recovered in [PR 409](https://github.com/ikawrakow/ik_llama.cpp/pull/409).
* April 21 2025: ik_llama.cpp builds and runs successfully on Android (using termux), see [PR 336](https://github.com/ikawrakow/ik_llama.cpp/pull/336)
* March 1 2025: Smart Expert Reduction for faster DeepSeek inference [PR 239](https://github.com/ikawrakow/ik_llama.cpp/pull/239) 
* Feb 25 2025: Tensor overrides for better control where model weights are stored (GPU or CPU) [PR 232](https://github.com/ikawrakow/ik_llama.cpp/pull/232)
* Feb 23 2025: `sweep-bench` - better performance benchmarking [PR 225](https://github.com/ikawrakow/ik_llama.cpp/pull/225)
* Feb 19 2025: `Q8_KV` - new type for 8-bit KV-cache quantization [PR 208](https://github.com/ikawrakow/ik_llama.cpp/pull/208)
* March 7 2025: Custom quantization mixes using regular expressions [PR 244](https://github.com/ikawrakow/ik_llama.cpp/pull/244)

## Performance improvements

* November 17 2026: Faster KQ-mask and QSA-bias fill for prompt processing [PR 2924](https://github.com/ikawrakow/ik_llama.cpp/pull/2924)
* November 16 2026: MoE decode with empty prompt or warmup off up to ~5x `tg` on CPU, ~2.6x with `-sm graph` on 2 GPUs [PR 2926](https://github.com/ikawrakow/ik_llama.cpp/pull/2926)
* November 16 2026: Reuse cached MoE experts during prompt processing with `--moe-cache-mib` [PR 2915](https://github.com/ikawrakow/ik_llama.cpp/pull/2915)
* November 14 2026: `qwen4exp` PP with partial GPU offload: tiled delta-net prompt kernel, single-upload F16 QSA bias, 64b-aligned CUDA pinned buffers [PR 2913](https://github.com/ikawrakow/ik_llama.cpp/pull/2913)
* November 13 2026: `dsv4`: fast device-side cache clear on sequence reset with a single stream [PR 2911](https://github.com/ikawrakow/ik_llama.cpp/pull/2911)
* November 11 2026:: CUDA: run `SSM_CONV` and Q/K RMS norms on the GPU when layers are in RAM [PR 2889](https://github.com/ikawrakow/ik_llama.cpp/pull/2889)
* November 10 2026: `DeepSeek-V4.1`: separate graph builder is now the default, giving much improved PP with `--swa-compress` [PR 2878](https://github.com/ikawrakow/ik_llama.cpp/pull/2878)
* November 6 2026: Transposed `comb` in `ggml_hc_pre` [PR 2848](https://github.com/ikawrakow/ik_llama.cpp/pull/2848)
* October 28 2026: CUDA fused indexer score kernel [PR 2784](https://github.com/ikawrakow/ik_llama.cpp/pull/2784), DMMV where available [PR 2781](https://github.com/ikawrakow/ik_llama.cpp/pull/2781), fused sigmoid+mul in delta-net [PR 2783](https://github.com/ikawrakow/ik_llama.cpp/pull/2783), fused SiTU IQK path for Raon [PR 2763](https://github.com/ikawrakow/ik_llama.cpp/pull/2763), pp512 round 2 for `qwen4exp` (+5.7% CPU PP, one fewer activation quantization) [PR 2777](https://github.com/ikawrakow/ik_llama.cpp/pull/2777)
* October 30 2026: CUDA static per-stream cuBLAS workspace [PR 2803](https://github.com/ikawrakow/ik_llama.cpp/pull/2803), shared expanded MLA prefill path for Raon [PR 2799](https://github.com/ikawrakow/ik_llama.cpp/pull/2799), dropped dense top-k mask in `qwen4exp` [PR 2801](https://github.com/ikawrakow/ik_llama.cpp/pull/2801), CPU activation quantization tuning [PR 2796](https://github.com/ikawrakow/ik_llama.cpp/pull/2796)
* October 29 2026: Reuse the DeepSeek-V4.1 decode graph [PR 2791](https://github.com/ikawrakow/ik_llama.cpp/pull/2791), dropped dense masks in DeepSeek-V4/V4.1 [PR 2787](https://github.com/ikawrakow/ik_llama.cpp/pull/2787) [PR 2779](https://github.com/ikawrakow/ik_llama.cpp/pull/2779), skipped indexer tensors in `MiniMax-M3` [PR 2788](https://github.com/ikawrakow/ik_llama.cpp/pull/2788), all-thread `pool_1d` [PR 2789](https://github.com/ikawrakow/ik_llama.cpp/pull/2789)
* October 28 2026: CUDA fused indexer score kernel [PR 2784](https://github.com/ikawrakow/ik_llama.cpp/pull/2784), DMMV where available [PR 2781](https://github.com/ikawrakow/ik_llama.cpp/pull/2781), fused sigmoid+mul in delta-net [PR 2783](https://github.com/ikawrakow/ik_llama.cpp/pull/2783), fused SiTU IQK path for Raon [PR 2763](https://github.com/ikawrakow/ik_llama.cpp/pull/2763)
* October 27 2026: CUDA radix-select indexer top-k [PR 2767](https://github.com/ikawrakow/ik_llama.cpp/pull/2767), fused grouped RMS norm in `qwen4exp` [PR 2768](https://github.com/ikawrakow/ik_llama.cpp/pull/2768)
* October 26 2026: Faster `Qwen3.8-Next` long-context CPU prefill [PR 2751](https://github.com/ikawrakow/ik_llama.cpp/pull/2751), `pp512` Qwen Flash Next optimizations [PR 2757](https://github.com/ikawrakow/ik_llama.cpp/pull/2757), SWA-bounded decoder replay for `DeepSeek-V4.1` [PR 2743](https://github.com/ikawrakow/ik_llama.cpp/pull/2743)
* October 25 2026: Faster `rms_norm` for `Qwen3.8-Flash-Next` [PR 2752](https://github.com/ikawrakow/ik_llama.cpp/pull/2752)
* October 23 2026: Sparse FA for `qwen4exp` QSA prefill [PR 2738](https://github.com/ikawrakow/ik_llama.cpp/pull/2738)
* October 22 2026: 🚀 Improved `pp`/`tg` performance for KT quants with AVX-512 [PR 2724](https://github.com/ikawrakow/ik_llama.cpp/pull/2724)
* October 22 2026: Sparse FA for `glm5next` DSA attention [PR 2723](https://github.com/ikawrakow/ik_llama.cpp/pull/2723)
* October 21 2026: Sparse FA for `DeepSeek-V4` compressed layers [PR 2714](https://github.com/ikawrakow/ik_llama.cpp/pull/2714)
* October 20 2026: AVX-512 kernels for `IQ1_S`/`IQ1_M` token generation [PR 2705](https://github.com/ikawrakow/ik_llama.cpp/pull/2705)
* October 12 2026: Better `IQ3_XXS_R4` TG performance on AVX-512+VNNI CPUs [PR 2633](https://github.com/ikawrakow/ik_llama.cpp/pull/2633)
* September 24 2026: Grouped `fused_rms_norm` [PR 2514](https://github.com/ikawrakow/ik_llama.cpp/pull/2514)
* September 17 2026: Faster `Q4_0_R8` and `MXFP4_R8` on AVX-512 VNNI CPUs [PR 2465](https://github.com/ikawrakow/ik_llama.cpp/pull/2465), faster `Q4_0_R8` GEMM on vanilla AVX2 CPUs [PR 2472](https://github.com/ikawrakow/ik_llama.cpp/pull/2472)
* August 28 2026: Faster `Qwen3.8-Flash-Next` TG on CUDA [PR 2373](https://github.com/ikawrakow/ik_llama.cpp/pull/2373)
* August 8 2026: Indexer top-k optimization [PR 2274](https://github.com/ikawrakow/ik_llama.cpp/pull/2274)
* July 30 2026: Faster long-context TG for `DeepSeek-V4` [PR 2201](https://github.com/ikawrakow/ik_llama.cpp/pull/2201)
* July 25 2026: `DeepSeek-V4` optimizations [PR 2169](https://github.com/ikawrakow/ik_llama.cpp/pull/2169)
* July 12 2026: Much better long-context PP for `GLM-DSA` on CUDA [PR 2109](https://github.com/ikawrakow/ik_llama.cpp/pull/2109)
* July 6 2026: Much better long-context PP for `GLM-DSA` on the CPU [PR 2074](https://github.com/ikawrakow/ik_llama.cpp/pull/2074)
* April 13 2026: Fused `rms_norm` + add [PR 1627](https://github.com/ikawrakow/ik_llama.cpp/pull/1627)
* February 18 2026: Better CPU performance for `Qwen3-Next` [PR 1283](https://github.com/ikawrakow/ik_llama.cpp/pull/1283)
* January 28 2026: Much faster long-context TG for `GLM-4.5/4.6/4.7/AIR` [PR 1193](https://github.com/ikawrakow/ik_llama.cpp/pull/1193) and `MiniMax-M2` [PR 1194](https://github.com/ikawrakow/ik_llama.cpp/pull/1194)
* January 25 2026: Much faster rng sampling [PR 1187](https://github.com/ikawrakow/ik_llama.cpp/pull/1187)
* December 24 2025: Fused norm [PR 1086](https://github.com/ikawrakow/ik_llama.cpp/pull/1086)
* December 16 2025: Much better TG speed with split mode "graph" [PR 1067](https://github.com/ikawrakow/ik_llama.cpp/pull/1067)
* November 5 2025: Much better CPU TG performance at long context for `GLM-4.5` [PR 899](https://github.com/ikawrakow/ik_llama.cpp/pull/899)
* October 13 2025: Attention mask tweaks for better long-context performance [PR 825](https://github.com/ikawrakow/ik_llama.cpp/pull/825)
* June 12 2025: Better GPU offload strategy for MoE models when using hybrid HPU/CPU inference, see [PR 520](https://github.com/ikawrakow/ik_llama.cpp/pull/520)
* May 13 2025: Better CPU FA performance for DeepSeek-Lite. [PR 410](https://github.com/ikawrakow/ik_llama.cpp/pull/410)
* May 11 2025: Slightly faster flash attention for DeepSeek models on CUDA, along with extending compatibility to Touring or newer GPUs. [PR 408](https://github.com/ikawrakow/ik_llama.cpp/pull/408)
* May 4 2025: Significant token generation performance improvement on CUDA with Flash Attention for GQA models. For details and benchmarks. [PR 370](https://github.com/ikawrakow/ik_llama.cpp/pull/370) 
* April 17 2025: Better CPU Flash Attention token generation performance. [PR 332](https://github.com/ikawrakow/ik_llama.cpp/pull/332)
* April 3 2025: Much faster MoE implementation on Metal. [PR 307](https://github.com/ikawrakow/ik_llama.cpp/pull/307) 
* March 25 2025: Better MoE performance on CUDA [PR 283](https://github.com/ikawrakow/ik_llama.cpp/pull/283)
* March 23 2025: Better batched processing speed for DeepSeek models [PR 282](https://github.com/ikawrakow/ik_llama.cpp/pull/282)
* March 18 2025: Reduce compute buffer size [PR 237](https://github.com/ikawrakow/ik_llama.cpp/pull/237)
* March 10 2025: Better TG performance for MoE models on CUDA [PR 248](https://github.com/ikawrakow/ik_llama.cpp/pull/248)
* Feb 23 2025: Fused FFN ops for faster MoE inference [PR 229](https://github.com/ikawrakow/ik_llama.cpp/pull/229)

## Flash-MLA

* October 20 2026: Reserve the MLA flash-attention work buffer for every consumer branch [PR 2710](https://github.com/ikawrakow/ik_llama.cpp/pull/2710)
* September 21 2026: Allocate the derived MLA weights with the backend's padded size [PR 2493](https://github.com/ikawrakow/ik_llama.cpp/pull/2493)
* July 6 2026: 🚀 MLA flash-attention decode on Pascal GPUs (`vec_f32` K=576/V=512), including `Q8_0` KV cache [PR 2079](https://github.com/ikawrakow/ik_llama.cpp/pull/2079)
* June 25 2026: Fix MLA flash-attention vector decode for asymmetric K/V head sizes on CUDA [PR 2031](https://github.com/ikawrakow/ik_llama.cpp/pull/2031)
* May 21 2026: Fused `dequant_hadamard` op for MLA tensor-parallel (`-khad`) [PR 1852](https://github.com/ikawrakow/ik_llama.cpp/pull/1852)
* May 20 2026: MLA tensor-parallel prompt-processing optimization [PR 1841](https://github.com/ikawrakow/ik_llama.cpp/pull/1841)
* April 16 2026: Allow all supported quantization types for FlashMLA on the CPU [PR 1641](https://github.com/ikawrakow/ik_llama.cpp/pull/1641)
* November 10 2025: DeepSeek FA optimizations [PR 929](https://github.com/ikawrakow/ik_llama.cpp/pull/929)
* May 7 2025: 🚀 FlashMLA-3 for DeepSeek models on CUDA. [PR 386](https://github.com/ikawrakow/ik_llama.cpp/pull/386). Caveat: Ampere or newer Nvidia GPU required
* March 21 2025: 🚀 FlashMLA-3: fastest CPU-only inference for DeepSeek models [PR 273](https://github.com/ikawrakow/ik_llama.cpp/pull/273)
* March 17 2025: 🚀 FlashMLA-2 performance improvements [PR 253](https://github.com/ikawrakow/ik_llama.cpp/pull/253)
* March 12 2025: Allow `Q8_0` KV cache with FlashMLA-2 on CUDA [PR 265](https://github.com/ikawrakow/ik_llama.cpp/pull/265)
* March 9 2025: 🚀 FlashMLA on CUDA [PR 247](https://github.com/ikawrakow/ik_llama.cpp/pull/247)
* March 8 2025: 🚀 Faster FlashMLA CPU implementation [PR 243](https://github.com/ikawrakow/ik_llama.cpp/pull/243)
* March 3 2025: 🚀 Introducing FlashMLA - MLA with Flash Attention [PR 240](https://github.com/ikawrakow/ik_llama.cpp/pull/240)
* Feb 27 2025: MLA without transposed cache [PR 235](https://github.com/ikawrakow/ik_llama.cpp/pull/235)
* Feb 13 2025: Allow `Q8_0` quantized cache with MLA [PR 206](https://github.com/ikawrakow/ik_llama.cpp/pull/206)
* Feb 11 2025: 🚀 Flash Attention support for DeepSeek models [PR 200](https://github.com/ikawrakow/ik_llama.cpp/pull/200)
* Feb 9 2025: 🚀 MLA for DeepSeek models [PR 188](https://github.com/ikawrakow/ik_llama.cpp/pull/188)

## Fixes

* November 17 2026: jinja: implement the `unique` filter for arrays; restores tool calling for GLM-5.3-Flash [PR 2934](https://github.com/ikawrakow/ik_llama.cpp/pull/2934)
* November 16 2026: CUDA: fix the wmma flash-attention store for `Dk != Dv` (head size 192/128 on Volta/Turing with `-mla 0 -fa 1`) [PR 2927](https://github.com/ikawrakow/ik_llama.cpp/pull/2927)
* November 16 2026: Server: allocate ban-rewind checkpoints only for requests with effective banned strings/regexes, correct restore position after a failed save [PR 2922](https://github.com/ikawrakow/ik_llama.cpp/pull/2922)
* November 16 2026: Server: accept `input_image` parts in `function_call_output` on `/v1/responses` [PR 2917](https://github.com/ikawrakow/ik_llama.cpp/pull/2917)
* November 11 2026: Fix quantized K-cache `vec_dot` in the generic CPU flash attention (ALiBi models, `-ctk q6_0` gave PPL 937) and multi-head indexer selection with `-ictk q8_KV`/`q8_0` [PR 2887](https://github.com/ikawrakow/ik_llama.cpp/pull/2887)
* November 10 2026: Fix delta-net perplexity when delta-net layers run on the CPU with a visible CUDA device; fix Arm CPU results for `IQ1_BN`, `Q8_0`, `Q5_1` and one-column `MUL_MAT` (also `Q4_0`, `Q4_1`, `Q5_0`, `Q6_0`, `IQ4_NL`, `MXFP4`); CUDA MMVQ no longer reads one row past the last weight row; Metal no longer aborts on models with `NVFP4_KS` tensors [PR 2881](https://github.com/ikawrakow/ik_llama.cpp/pull/2881)
* November 8 2026: Do not disable flash attention when LoRA adaptors are used [PR 2867](https://github.com/ikawrakow/ik_llama.cpp/pull/2867)
* October 29 2026:Server: media parts use a random per-process marker, so quoted `<__media__>` text can no longer hijack image chunks or break prompt-cache extension [PR 2800](https://github.com/ikawrakow/ik_llama.cpp/pull/2800)
* October 28 2026: `-sm graph`/`-sm attn`: refuse tensor overrides of router tensors (`ffn_gate_inp`, its bias, `exp_probs_b`, Gemma4 `ffn_gate_inp.scale`) while routed experts stay split; such overrides crashed or silently dropped the router bias. Moving the router with its experts is still allowed. [PR 2778](https://github.com/ikawrakow/ik_llama.cpp/pull/2778)
* October 22 2026: Fix `IQ5_KS_R16` AVX-512+VNNI GEMM [PR 2731](https://github.com/ikawrakow/ik_llama.cpp/pull/2731)
* October 18 2026: CUDA: fix double-counted KV block in the new MMA FA [PR 2698](https://github.com/ikawrakow/ik_llama.cpp/pull/2698)
* October 14 2026: Fix `--prefetch-experts` being a no-op for CPU-only graphs [PR 2667](https://github.com/ikawrakow/ik_llama.cpp/pull/2667)
* October 13 2026: Fix AVX2 GEMM for `IQ4_XS`, `IQ4_KSS`, `IQ5_KS` [PR 2664](https://github.com/ikawrakow/ik_llama.cpp/pull/2664)
* October 2 2026: Fix V-cache store for 3-D V without flash attention [PR 2581](https://github.com/ikawrakow/ik_llama.cpp/pull/2581)
* March 27 2026: Fix CUDA Hadamard transform bug [PR 1526](https://github.com/ikawrakow/ik_llama.cpp/pull/1526)
* March 26 2026: Fix CPU flash attention with bf16 KV cache [PR 1521](https://github.com/ikawrakow/ik_llama.cpp/pull/1521)
* December 5 2025: CUDA: fix FA on Pascal GPUs [PR 1036](https://github.com/ikawrakow/ik_llama.cpp/pull/1036)
* November 24 2025: Fix `Q6_0` dequantization [PR 1005](https://github.com/ikawrakow/ik_llama.cpp/pull/1005)
* November 6 2025: Fix `iqk_mul_mat` when the number of rows is not a multiple of the repack rows [PR 911](https://github.com/ikawrakow/ik_llama.cpp/pull/911)
* October 13 2025: Fix incomplete UTF-8 characters in streaming completions [PR 810](https://github.com/ikawrakow/ik_llama.cpp/pull/810)
* May 23 2025: Fix bug in MMVQ kernel [PR 446](https://github.com/ikawrakow/ik_llama.cpp/pull/446)
* May 16 2025: Fix AVX2 implementation of `IQ4_K, IQ4_KS, IQ5_K, IQ6_K` [PR 427](https://github.com/ikawrakow/ik_llama.cpp/pull/427)
* May 15 2025: Fix standard attention on the CPU [PR 421](https://github.com/ikawrakow/ik_llama.cpp/pull/421)
* May 13 2025: Fix SER. CPU: [PR 415](https://github.com/ikawrakow/ik_llama.cpp/pull/415) CUDA: [PR 416](https://github.com/ikawrakow/ik_llama.cpp/pull/416)
* May 13 2025: Fix imatrix calculation for MLA models [PR 411](https://github.com/ikawrakow/ik_llama.cpp/pull/411)
* May 12 2025: Fix new CUDA FA on Touring [PR 413](https://github.com/ikawrakow/ik_llama.cpp/pull/413)

## Resources

There is no single reference for all new `ik_llama.cpp` features. Pull requests usually contain the details, so browsing them is often the best way to learn about a feature and how to use it. In addition:
* [The Wiki page](https://github.com/ikawrakow/ik_llama.cpp/wiki) has performance comparisons to mainline `llama.cpp`
* [This guide](https://github.com/ikawrakow/ik_llama.cpp/discussions/258) is a good place to start if you came here because of DeepSeek models
* [This discussion](https://github.com/ikawrakow/ik_llama.cpp/discussions/266) is about running DeepSeek-V3/R1 on a 16 x 3090 setup
* [This discussion](https://github.com/ikawrakow/ik_llama.cpp/discussions/8) describes the new quantization types available in `ik_llama.cpp`

## Testing

### Function Calls Tests

To run the function calls test suite:

```bash
cd build
cmake --build . --target test-function-calls
./bin/test-function-calls
```

The test suite covers parser functionality, streaming, error handling, content cleaning, and server integration. All tests should pass to ensure production readiness.

## Contributing

Contributions in form of pull requests, issue submissions (bug reports, feature requests), or general discussions, are welcome.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Documentation

- [Server](examples/server/README.md)
- [GBNF grammars](grammars/README.md)
- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [Pascal and Volta GPUs](docs/pascal-volta.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)

## Seminal papers and background on the models

Start with the technical report or model card of the model you run. The papers below cover the architecture and techniques implemented here: MoE, MLA, linear/hybrid and sparse attention, MTP, KV-cache compression, quantization, and speculative decoding.

**Foundational background:**
- LLaMA:
    - [Introducing LLaMA: A foundational, 65-billion-parameter large language model](https://ai.facebook.com/blog/large-language-model-llama-meta-ai/)
    - [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
- GPT-3
    - [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- GPT-3.5 / InstructGPT / ChatGPT:
    - [Aligning language models to follow instructions](https://openai.com/research/instruction-following)
    - [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE)](https://arxiv.org/abs/2104.09864)
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
- [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135), [FlashAttention-2](https://arxiv.org/abs/2307.08691), [FlashAttention-3](https://arxiv.org/abs/2407.08608)
- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752), [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2)](https://arxiv.org/abs/2405.21060)

**Model reports (families with runtime support):**
- [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)
- [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763) and [GLM-5.3-Flash](https://docs.z.ai/guides/vlm/glm-5.3-flash)
- [GLM-OCR Technical Report](https://arxiv.org/abs/2603.10910)
- [On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/abs/2608.30320) (Qwen3.8-Flash-Next)
- [Gemma 4 Technical Report](https://arxiv.org/abs/2607.02770), including Gemma 4 12B
- [Muse Glimmer 30B: An On-Device Agentic Model](https://arxiv.org/abs/2610.24628)

**Architecture and attention:**
- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) (MLA)
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) (MLA and MTP)
- [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556) (DSA)
- [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) (GDN)
- [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392) (MSA)

**Quantization:**
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)
- [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)
- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](https://arxiv.org/abs/2402.04396)
- [QTIP: Quantization with Trellises and Incoherence Processing](https://arxiv.org/abs/2406.11235)
- [The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits (BitNet b1.58)](https://arxiv.org/abs/2402.17764) and [BitNet b1.58 2B4T Technical Report](https://arxiv.org/abs/2504.12285)

**Inference acceleration:**
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)
- [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036)

## Completions
Command-line completion is available for some environments.

#### Bash Completion
```bash
$ build/bin/llama-cli --completion-bash > ~/.llama-completion.bash
$ source ~/.llama-completion.bash
```
Optionally this can be added to your `.bashrc` or `.bash_profile` to load it
automatically. For example:
```console
$ echo "source ~/.llama-completion.bash" >> ~/.bashrc
```

## Dependencies

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [stb-image](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [miniaudio.h](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
