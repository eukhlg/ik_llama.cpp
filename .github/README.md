# ik_llama.cpp with extra NUMA modes

This is a fork of [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), itself a performance-focused fork of [llama.cpp](https://github.com/ggerganov/llama.cpp) (see the original README below). It adds extra NUMA modes for faster CPU inference on multi-socket and multi-NUMA-node servers, tools for collecting detailed generation statistics, and general bug fixes and performance improvements.
The most useful features and improvements are being contributed back to upstream.

## Background

On a multi-socket machine, plain CPU inference scales poorly: model weights often live on one NUMA node, so threads on another socket read them remotely over the inter-socket link (**UPI / Infinity Fabric**). Cross-socket traffic, uneven workloads and synchronization overhead prevent both sockets from fully utilizing their memory bandwidth and compute power. Adding a second socket can even **make token generation slower**. The extra NUMA modes address these problems by keeping as much data as possible node-local and distributing computation efficiently across sockets.

<details>
<summary><h3>NUMA mirroring</h3></summary>

The NUMA mirroring code is borrowed from the upstream
[mikechambers84/ik_llama.cpp](https://github.com/mikechambers84/ik_llama.cpp/tree/numa-mirror)
`numa-mirror` branch by Mike Chambers. This fork merges it into current ik_llama.cpp `main`,
keeps it up to date (last sync: acb18b1d, 2026-12-07), and adds the changes below.

## Features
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
  time per request −20%, rollback 2.2 → 1.7 ms, generation +3.7% .
- **Faster, stricter mirror setup:** the per-node weight and KV copies are made in parallel by
  each node's own CPUs (mirror copy 3.8 s instead of 20.7 s), and a mirror that does not fit
  in free RAM now fails at startup instead of silently running unmirrored.
- **Residency report (mirror and shard):** every start logs where the weight copies (per class:
  experts, dense, output, tables, small), the one-copy tables, the KV copies and the delta-net
  state actually are; the KV copies are checked again once the first 512 cells are written.
  Uses `move_pages`; where it is refused (Docker's default seccomp profile, even with
  `SYS_NICE`), a best-effort `mincore` + `get_mempolicy` sample.


## How to use it
- Needs Linux, two or more NUMA nodes, and RAM for one copy of the model per node. Implies
  `--no-mmap`.
- `--numa-mirror weights|kv|all|none` chooses what to mirror (default `all`). `llama-bench`
  accepts `--numa mirror` only.

```bash
./build/bin/llama-server -m model.gguf --numa mirror -t <all cores> -cr <cpus>
```

- `-cr <cpus>` pins thread *i* to the *i*-th listed CPU. List node 0's CPUs first, then node
  1's (e.g. `-cr 0-23`).
- Try a few `-t` values: generation can be fastest below the full core count.
- Turn off kernel NUMA balancing: `echo 0 | sudo tee /proc/sys/kernel/numa_balancing`.
- For Qwen3.5 / Qwen3.6 MoE with MTP, add
  `-rtr -mtprot iq4_xs -ub 1024 --spec-type mtp:n_max=3,p_min=0.75`.
  `-ub 1024` makes prompt processing 8–9% faster at 4k–8k tokens.

</details>

`--numa mirror` keeps one **full, node-local copy** of the read-mostly data on **every NUMA
node**:

- **Model weights** are duplicated once per node.
- **The KV cache** is duplicated once per node (writes are replicated to all copies; reads
  stay local).
- **Inference threads are pinned per node** and only ever touch their node-local copies, so
  no model data is read across the inter-socket link.
- A **NUMA-aware hierarchical barrier** keeps per-op thread synchronization (otherwise a
  major cross-socket cost during token generation) from becoming the new bottleneck.

With one model copy per node, token generation is 1.5–1.8× as fast as --numa isolate and 1.8–2.2× as fast as --numa distribute, with smaller gains in prompt processing (PP). //correct

The trade-off is memory: mirroring uses **N× RAM** (`N` = number of NUMA nodes), so the
model must fit that many times. Because of this, `--numa mirror` implies `--no-mmap`. To
avoid this memory overhead, use **`--numa shard`**.

<details>
<summary><h3>NUMA sharding - Merged Upstream</h3></summary>

## Features
- **Fixed row ownership:** Each tensor has one fixed split boundary (`B = rows / 2` rounded down to 16; per half for merged gate/up experts) regardless of thread count. Dense matmuls split rows by node first and then across threads, while MoE experts pull row chunks from a per-node queue. Shard mode always uses this dispatch for every batch size and batched shapes; `--numa mirror` can opt in via `GGML_NUMA_OWNER_SPLIT`.
- **Dense gate/up sharded:** the fused dense up/gate op computes node-owned rows too, so dense gate/up and shared-expert projections are sharded like other weights (Qwen3.5 2B: 1.34 of 1.86 GiB sharded; gemma4 26B: 15.11 of 15.89 GiB).
- **One copy of token lookup tables:** `token_embd` and per-layer token embeddings are kept once, first half on node 0 and second half on node 1 (in whole 2 MiB pages); each token reads only a few rows. A table tied to the output head stays mirrored.
- **Fail-fast holes:** Pages a node doesn't own are never backed and can't be read, so a read outside a node's rows stops the server instead of returning zeros. Kernels and a graph check name the op and tensor when a sharded weight would be read outside its owned rows.
- **Bounded setup peak:** Node copies are populated in 512 MiB windows and the source pages are freed right after each window, keeping peak loading RAM near the final footprint (Qwen3.6-35B-A3B: 22.7 GiB) instead of the original model plus all copies (41.8 GiB).
- **Interleaved loading and a per-node check:** large weight buffers are interleaved over both nodes before the model is read, so node 0 is not nearly full when its copy is placed (Qwen3.5-122B now loads on the 64 GB test VM). Before placement, the peak on each node is estimated; if it does not fit, the server stops with "insufficient free RAM on node N" instead of being killed by the OOM killer.
- **Reserved, not committed:** node copies are reserved without access and only the owned pages are made writable, window by window, so the commit charge follows the populated pages (`Committed_AS` 101 → 58 GB in the test); strict overcommit (`vm.overcommit_memory=2`) works.

## How to use it

- Needs Linux and exactly two NUMA nodes.
- Raise the memory-mapping limit (about 128,000 mappings on Qwen3.6-35B-A3B; the server checks
  it at startup): `echo 1048576 | sudo tee /proc/sys/vm/max_map_count`.
- Works in `llama-cli`, `llama-server` and the other tools with the common arguments, not in
  `llama-bench`. `--numa-mirror` must include `weights`.
- Not supported: expert prefetch, the MoE cache, the guard audit, and a second context on the
  same model that needs the up/gate expert merge again.

```
./build/bin/llama-server -m model.gguf --numa shard -t <all cores> -cr <cpus>
```

</details>

`--numa shard` is a memory-saving variant of mirror mode: each node keeps only its own half
of the rows for large weights and computes only those rows, so it never needs the other
half.

- **Large model weights are split in half by row:** node 0 owns the top half of each eligible
  weight matrix and node 1 owns the bottom half (covering ~96% of model weights on
  Qwen3.6-35B-A3B). Only a node's assigned rows are backed by physical RAM.
- **Token lookup tables are kept once:** `token_embd` and per-layer token embeddings, first
  half on node 0 and second half on node 1; each token reads only a few rows.
- **Small weights and the KV cache stay mirrored:** the output head, norms, routers, small
  tensors, weights with views such as merged QKV, the `-mtprot` output head and the KV cache
  are still duplicated on both nodes, so every node reads them locally.
- **Inference threads compute only their node's rows:** each socket runs matrix
  multiplications strictly on its own weight rows with its own local threads, avoiding
  cross-socket memory reads.
- **Uses the same NUMA-aware barrier** as mirror mode to keep per-op thread synchronization
  fast across sockets.

![Memory per NUMA node with --numa shard](docs/images/numa-shard-memory.svg)

*Qwen3.6-35B-A3B Q4_K_M on two nodes, `-c 16384`, steady state after the benchmark requests:
process pages per node, including the KV cache and, on node 0, the compute buffers.*

`--numa shard` generates at mirror speed (−2.5% to +1.7%) and processes prompts as fast or
faster, with one model copy in total: 1.03–1.06× the memory of `distribute` on large MoE models,
where mirror needs 1.85–1.97×. It also runs models too large to mirror, 1.5–1.9× as fast as
`distribute` (see [Benchmarks](#benchmarks), 11 models).

<details>
<summary><h3>NUMA tensor parallelelism </h3></summary>

</details>

--numa tp` <> description


<details>
<summary><h3>General Improovments</h3></summary>
Several general changes have since been merged upstream; they are marked with their pull request.

- **Faster delta-net (Qwen3-Next / Qwen3.5 / Qwen3.6 linear attention):** Splits work evenly across CPU threads with a faster AVX-512 path.
- **Shared small-batch activation quantization:** For small 1–3 token batches (token generation and MTP), spreads activation quantization across all threads instead of limiting it to one thread per row.
- **Split-K attention for multi-token decode** (merged upstream: [#3005](https://github.com/ikawrakow/ik_llama.cpp/pull/3005)): Splits the KV cache across all threads when verifying 2–7 tokens (previously only for 1) and sizes chunks to fit in L2 cache—making flash attention 7–22% faster at 0.5k–14k context.
- **Cheaper rollback after rejected MTP drafts** (merged upstream: [#3006](https://github.com/ikawrakow/ik_llama.cpp/pull/3006)): Uses all pinned compute threads in parallel to restore the ~66 MB recurrent state instead of a single thread (cutting restore time from 5.1 to 2.2 ms).
- **Sampling fast path:** Skips building a huge 248k-entry candidate array when only the top token or top-k logits matter, falling back safely whenever grammar, biases, or ties require the full path (638 → 59 µs greedy; 493 → 124 µs at temp 0.7). Incorporates upstream shortcuts ([#3001](https://github.com/ikawrakow/ik_llama.cpp/pull/3001), [#3022](https://github.com/ikawrakow/ik_llama.cpp/pull/3022)), with the remaining cases open in [#3007](https://github.com/ikawrakow/ik_llama.cpp/pull/3007).
- **Position-independent activations in fused up/gate** (open upstream: [#3127](https://github.com/ikawrakow/ik_llama.cpp/pull/3127)): SiLU, GELU and SITU computed the last partial vector of each call with narrower vectors or scalar `expf`, which round differently, so a value depended on the thread partition of the row range. Every element now goes through the widest vector path, with the tail zero-padded (no measurable speed change).
- **Transparent huge pages** are requested for large CPU buffers (weights, KV cache), which would otherwise get 4 KB pages with the common THP `madvise` setting; `GGML_THP` sets this per allocation class.
- **Fix: SSM_CONV layout dispatch** now checks `src[3]` instead of `src[4]` (merged upstream: [#3003](https://github.com/ikawrakow/ik_llama.cpp/pull/3003)).

Together, the rollback and sampling changes made generation +5.7% faster (greedy) and +4.2% (temperature 0.7)—or +2.3% / +2.6% with repetition penalties on—with byte-identical output.
</details>


---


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

**Setup:** Dell PowerEdge R650xs, 2× Xeon Gold 6326, VMware ESXi VM with 24 vCPU / 64 GB in
2 vNUMA nodes (12 vCPU each), kernel NUMA balancing off, THP `madvise`; `llama-server -np 1` in a
Docker container with `--cap-add SYS_NICE`. Models as pulled by Ollama (tags shown), plus
Qwen3.5-122B-A10B UD-IQ3_XXS.

**Method:** per model, one start in each mode, then a short prompt (768 tokens generated) and a
~7k-token prompt (256 tokens generated), temperature 0, `-c 16384 -rtr -ub 1024`; with MTP
(`-mtprot iq4_xs --spec-type mtp:n_max=3,p_min=0.75`) where the model has an MTP layer.

- `isolate`: one node (CPUs 0–11, memory node 0), 12 threads. `distribute`: both nodes, one copy,
  24 threads. `mirror` / `shard`: 24 threads, `-cr 0-23`.
- RSS steady = VmRSS after the requests; pages = process pages per node (`numa_maps`); load peak
  = VmHWM at startup. In brackets, where not 1: memory × `distribute` of the same model (one copy); speed × `isolate`
  (one node), or × `distribute` for the three models that do not fit one node.
- One start per mode: a survey, not a paired comparison; differences under ~2% are noise.
- Builds: 28946fa0; the Qwen3.5-122B rows on e276fab1 (interleaved loading, position-independent
  activations). gpt-oss:120b (65 GB) does not fit this VM in any mode.

| Mode | RSS steady (GiB) | Pages node 0 / node 1 (GiB) | Load peak (GiB) | Gen short (tok/s) | Gen long (tok/s) | Prompt 7k (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| **qwen3.5:0.8b** | | | | | | |
| `isolate` | 1.34 | 1.33 / 0.01 | 1.07 | 78.1 | 70.6 | 1291 |
| `distribute` | 1.34 | 0.82 / 0.52 | 1.07 | 63.4 (×0.81) | 56.2 (×0.80) | 1711 (×1.33) |
| `mirror` | 2.29 (×1.71) | 1.16 / 1.13 | 2.02 (×1.89) | 123.1 (×1.58) | 108.6 (×1.54) | 1759 (×1.36) |
| `shard` | 1.81 (**×1.35**) | 0.92 / 0.89 | 1.77 (**×1.65**) | 125.2 (**×1.60**) | 110.5 (**×1.57**) | 1765 (**×1.37**) |
| **qwen3.5:2b** | | | | | | |
| `isolate` | 2.46 | 2.45 / 0.01 | 2.19 | 35.6 | 33.7 | 766 |
| `distribute` | 2.46 | 1.46 / 1.00 | 2.19 | 33.8 (×0.95) | 31.7 (×0.94) | 1149 (×1.50) |
| `mirror` | 4.54 (×1.85) | 2.28 / 2.25 | 4.26 (×1.95) | 61.3 (×1.72) | 57.4 (×1.70) | 1185 (×1.55) |
| `shard` | 3.19 (**×1.30**) | 1.71 / 1.48 | 3.39 (**×1.55**) | 62.1 (**×1.74**) | 58.1 (**×1.72**) | 1189 (**×1.55**) |
| **granite3.1-moe** | | | | | | |
| `isolate` | 3.10 | 3.10 / 0.01 | 2.96 | 95.3 | 47.4 | 616 |
| `distribute` | 3.11 | 1.22 / 1.89 | 2.96 | 64.6 (×0.68) | 39.7 (×0.84) | 1111 (×1.80) |
| `mirror` | 6.00 (×1.93) | 3.04 / 2.96 | 5.86 (×1.98) | 140.8 (×1.48) | 78.1 (×1.65) | 1116 (×1.81) |
| `shard` | 4.25 (**×1.37**) | 2.17 / 2.08 | 4.57 (**×1.54**) | 142.2 (**×1.49**) | 77.8 (**×1.64**) | 1126 (**×1.83**) |
| **gpt-oss:20b** | | | | | | |
| `isolate` | 13.93 | 13.93 / 0.01 | 13.73 | 20.0 | 18.3 | 239 |
| `distribute` | 13.94 | 7.71 / 6.23 | 13.73 | 17.5 (×0.88) | 16.5 (×0.90) | 451 (×1.89) |
| `mirror` | 27.52 (×1.97) | 13.71 / 13.82 | 27.31 (×1.99) | 35.3 (×1.76) | 32.8 (×1.79) | 454 (×1.90) |
| `shard` | 15.95 (**×1.14**) | 7.92 / 8.03 | 16.23 (**×1.18**) | 35.4 (**×1.77**) | 32.3 (**×1.77**) | 455 (**×1.90**) |
| **gemma4:26b** | | | | | | |
| `isolate` | 19.85 | 19.85 / 0.01 | 19.49 | 19.2 | 17.5 | 261 |
| `distribute` | 19.86 | 8.70 / 11.16 | 19.49 | 16.3 (×0.85) | 15.0 (×0.86) | 475 (×1.82) |
| `mirror` | 39.19 (×1.97) | 19.64 / 19.54 | 38.82 (×1.99) | 32.5 (×1.69) | 29.3 (×1.67) | 484 (×1.85) |
| `shard` | 24.16 (**×1.22**) | 12.23 / 11.94 | 24.28 (**×1.25**) | 33.0 (**×1.72**) | 29.5 (**×1.69**) | 492 (**×1.89**) |
| **inkling-2-mini** | | | | | | |
| `isolate` | 20.01 | 20.01 / 0.01 | 19.55 | 15.7 | 13.7 | 155 |
| `distribute` | 20.02 | 9.82 / 10.20 | 19.56 | 12.0 (×0.76) | 11.0 (×0.80) | 248 (×1.60) |
| `mirror` | 39.43 (×1.97) | 20.01 / 19.42 | 38.96 (×1.99) | 24.9 (×1.59) | 22.2 (×1.62) | 252 (×1.63) |
| `shard` | 23.71 (**×1.18**) | 11.89 / 11.82 | 23.73 (**×1.21**) | 24.5 (**×1.56**) | 21.7 (**×1.58**) | 276 (**×1.78**) |
| **qwen3.6:35b-a3b (MTP)** | | | | | | |
| `isolate` | 24.71 | 24.70 / 0.01 | 21.23 | 35.7 | 33.7 | 273 |
| `distribute` | 24.71 | 16.40 / 8.31 | 21.24 | 29.8 (×0.83) | 28.6 (×0.85) | 413 (×1.51) |
| `mirror` | 45.61 (×1.85) | 24.41 / 21.20 | 42.14 (×1.98) | 62.2 (×1.74) | 56.9 (×1.69) | 447 (×1.64) |
| `shard` | 26.20 (**×1.06**) | 14.34 / 11.85 | 22.72 (**×1.07**) | 61.4 (**×1.72**) | 56.5 (**×1.68**) | 486 (**×1.78**) |
| **qwen3.5:35b-a3b** | | | | | | |
| `isolate` | 20.85 | 20.84 / 0.01 | 20.20 | 29.2 | 27.3 | 319 |
| `distribute` | 20.85 | 12.64 / 8.21 | 20.20 | 24.2 (×0.83) | 22.5 (×0.82) | 509 (×1.60) |
| `mirror` | 40.93 (×1.96) | 20.70 / 20.23 | 40.28 (×1.99) | 46.5 (×1.59) | 44.2 (×1.62) | 522 (×1.64) |
| `shard` | 22.02 (**×1.06**) | 11.18 / 10.84 | 21.84 (**×1.08**) | 46.5 (**×1.59**) | 43.1 (**×1.58**) | 561 (**×1.76**) |
| **qwen4:35b (MTP)** | | | | | | |
| `isolate` | — | does not fit one node | | | | |
| `distribute` | 38.34 | 22.85 / 15.49 | 34.42 | 23.5 | 20.8 | 298 |
| `mirror` | — | 2× weights > 64 GB | | | | |
| `shard` | 40.23 (**×1.05**) | 21.24 / 18.99 | 36.50 (**×1.06**) | 43.4 (**×1.85**) | 31.7 (**×1.52**) | 344 (**×1.15**) |
| **qwen3-next:80b** | | | | | | |
| `isolate` | — | does not fit one node | | | | |
| `distribute` | 48.22 | 25.86 / 22.36 | 47.43 | 20.3 | 19.1 | 384 |
| `mirror` | — | 2× weights > 64 GB | | | | |
| `shard` | 49.75 (**×1.03**) | 25.18 / 24.57 | 49.43 (**×1.04**) | 39.4 (**×1.94**) | 36.1 (**×1.89**) | 458 (**×1.19**) |
| **Qwen3.5-122B IQ3_XXS (MTP)** | | | | | | |
| `isolate` | — | does not fit one node | | | | |
| `distribute` | 50.29 | 26.26 / 24.02 | 46.10 | 13.4 | 13.8 | 192 |
| `mirror` | — | 2× weights > 64 GB | | | | |
| `shard` | 52.28 (**×1.04**) | 27.03 / 25.26 | 48.10 (**×1.04**) | 20.5 (**×1.53**) | 21.0 (**×1.52**) | 214 (**×1.11**) |

**Exactness:** `distribute`, `mirror` and `shard` give identical outputs on all 11 models at
temperature 0. `isolate` (12 threads) differs on some models. This is expected floating-point
behaviour, not a defect: with a different thread count, some sums (e.g. split-K attention) are added
in a different order, which can flip a near-tie between tokens. At the same thread count the output
is the same: the three 24-thread modes match exactly.