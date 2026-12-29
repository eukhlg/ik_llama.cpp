# ik_llama.cpp with extra NUMA modes

This is a fork of [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), itself a performance-focused fork of [llama.cpp](https://github.com/ggerganov/llama.cpp) (see the [original README](../README.md)). It adds extra NUMA modes for faster CPU inference on multi-socket and multi-NUMA-node servers, tools for collecting detailed generation statistics, and general bug fixes and performance improvements.
The most useful features and improvements are being contributed back to upstream.

## Background

On a multi-socket machine, plain CPU inference scales poorly: model weights often live on one NUMA node, so threads on another socket read them remotely over the inter-socket link (**UPI / Infinity Fabric**). Cross-socket traffic, uneven workloads and synchronization overhead prevent both sockets from fully utilizing their memory bandwidth and compute power. Adding a second socket can even **make token generation slower**. The extra NUMA modes address these problems by keeping as much data as possible node-local and distributing computation efficiently across sockets.

## Where to find it

| Feature | Branch | Build option |
|---|---|---|
| `--numa shard` | upstream `main` and `production` (this branch) | `-DGGML_NUMA_SHARD=ON` |
| `--numa mirror` | [`feature/numa-mirror`](https://github.com/eukhlg/ik_llama.cpp/tree/feature/numa-mirror) | `-DGGML_NUMA_MIRROR=ON` |
| `--numa tp` (experimental) | [`feature/numa-tp`](https://github.com/eukhlg/ik_llama.cpp/tree/feature/numa-tp) | `-DGGML_NUMA_SHARD=ON` |
| Diagnostics | [`feature/instrumentation`](https://github.com/eukhlg/ik_llama.cpp/tree/feature/instrumentation), can be merged into all of these | `-DGGML_INSTRUMENTATION=ON` |

<details>
<summary><h3>NUMA mirroring</h3></summary>

The idea and the first implementation come from the `numa-mirror` branch of [mikechambers84/ik_llama.cpp](https://github.com/mikechambers84/ik_llama.cpp/tree/numa-mirror) by Mike Chambers. The current version in [`feature/numa-mirror`](https://github.com/eukhlg/ik_llama.cpp/tree/feature/numa-mirror) is built on the code of `--numa shard` in upstream `main`: thread placement, barrier, KV cache and recurrent state are shared between both modes. It generates the same text as the older version in `cpu-opt`, at the same speed (−1.0% to +0.1%).

## Features
- **All weights on every node:** also the experts, merged up/gate tensors and the MTP output layer requantized with `-mtprot`. The work is split between all threads as without NUMA, and each thread reads the copy of its own node.
- **Parallel KV/state replication:** writes to the KV cache are copied to the other nodes by all threads, split by bytes instead of by rows.
- **Node-local recurrent state:** the delta-net state is placed on the NUMA node that processes its heads. A rollback after rejected MTP drafts copies each node's part on that node.
- **Node-local MTP checkpoints:** the snapshots of the recurrent state, written in every verification pass, are placed the same way before their first use.
- **Memory check before loading:** a model that does not fit stops at startup and shows the needed and the available memory, in total or per node, instead of running without mirroring.

## How to use it
- Needs Linux, two or more NUMA nodes, and RAM for one copy of the model per node. Implies `--no-mmap`.
- Works in `llama-server`, `llama-cli` and the other tools with the common arguments, not in `llama-bench`.
- Not supported: `--mlock`. Not tested: expert prefetch and the MoE cache.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_NUMA_MIRROR=ON
cmake --build build --config Release -j$(nproc)

./build/bin/llama-server -m model.gguf --numa mirror -t <all cores>
```

See [Tips](#tips-for-all-numa-modes) for more options.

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

With one model copy per node:

| `--numa mirror` compared with | Token generation | Prompt processing (PP) | Memory |
|---|---|---|---|
| `--numa isolate` (one node) | 1.5–1.8× | 1.4–1.9× | 1.71–1.98× |
| `--numa distribute` (both nodes, one copy) | 1.8–2.2× | 1.00–1.08× | 1.71–1.97× |

PP is limited by compute more than by memory bandwidth, so it gains from the cores of the second socket, but little from the second copy.

The trade-off is memory: mirroring uses **N× RAM** (`N` = number of NUMA nodes), so the
model must fit that many times. Because of this, `--numa mirror` implies `--no-mmap`. To
avoid this memory overhead, use **`--numa shard`**.

<details>
<summary><h3>NUMA sharding (merged upstream)</h3></summary>

## Features
- **Fixed row ownership:** Each tensor has one fixed split boundary (`B = rows / 2` rounded down to 16; per half for merged gate/up experts) regardless of thread count. Dense matmuls split rows by node first and then across threads, while MoE experts pull row chunks from a per-node queue.
- **Dense gate/up sharded:** the fused dense up/gate op computes node-owned rows too, so dense gate/up and shared-expert projections are sharded like other weights (Qwen3.5 2B: 1.34 of 1.86 GiB sharded; gemma4 26B: 15.11 of 15.89 GiB).
- **One copy of token lookup tables:** `token_embd` and per-layer token embeddings are kept once, first half on node 0 and second half on node 1 (in whole 2 MiB pages); each token reads only a few rows. A table tied to the output head stays mirrored.
- **Fail-fast holes:** Pages a node doesn't own are never backed and can't be read, so a read outside a node's rows stops the server instead of returning zeros. Kernels and a graph check name the op and tensor when a sharded weight would be read outside its owned rows.
- **Bounded setup peak:** Node copies are populated in 512 MiB windows and the source pages are freed right after each window, keeping peak loading RAM near the final footprint (Qwen3.6-35B-A3B: 22.7 GiB) instead of the original model plus all copies (41.8 GiB).
- **Placed before loading, with a check per node:** the pages of the weights are bound to their nodes before the model is read, so one node does not fill up first. The peak on each node is estimated before; if it does not fit, the server stops with "insufficient RAM on node N" instead of being killed by the OOM killer.
- **Reserved, not committed:** node copies are reserved without access and only the owned pages are made writable, window by window, so the commit charge follows the populated pages (`Committed_AS` 101 → 58 GB in the test); strict overcommit (`vm.overcommit_memory=2`) works.
- **Balanced threads:** the AVX-512 delta-net and the attention of 2–7 tokens are split so that all threads of both nodes have work, also when there are fewer heads or tokens than threads.
- **Respects the CPUs of the process:** threads are pinned only to CPUs that the process may use (`taskset`, `--cpuset-cpus`, cgroups), and each thread is placed on the node whose rows it computes. SMT siblings are used last.

## Pull requests

| Pull request | Status | What it does |
|---|---|---|
| [#3134](https://github.com/ikawrakow/ik_llama.cpp/pull/3134) | merged | `--numa shard` |
| [#3194](https://github.com/ikawrakow/ik_llama.cpp/pull/3194) | merged | fixes after the first version |
| [#3216](https://github.com/ikawrakow/ik_llama.cpp/pull/3216) | merged | NUMA pinning fix: keep the CPU affinity of the process, better placement of the threads |
| [#3224](https://github.com/ikawrakow/ik_llama.cpp/pull/3224) | merged | balanced AVX-512 delta-net, checkpoints placed to match it |
| [#3279](https://github.com/ikawrakow/ik_llama.cpp/pull/3279) | merged | attention of 2–7 tokens with a shared index split by query and head |
| [#3313](https://github.com/ikawrakow/ik_llama.cpp/pull/3313) | in review | new loader: loads the weights directly to their node, without sparse copies. Fixes for CUDA and `-muge`, and row ownership for more than two nodes ([#3296](https://github.com/ikawrakow/ik_llama.cpp/pull/3296) by Nicolas Dreno) |

## How to use it

- Needs Linux and exactly two NUMA nodes.
- Raise the memory-mapping limit (about 128,000 mappings on Qwen3.6-35B-A3B; the server checks
  it at startup): `echo 1048576 | sudo tee /proc/sys/vm/max_map_count`.
- Works in `llama-cli`, `llama-server` and the other tools with the common arguments, not in
  `llama-bench`. Implies `--no-mmap`.
- Not supported: `--mlock`, expert prefetch and the MoE cache.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_NUMA_SHARD=ON
cmake --build build --config Release -j$(nproc)

./build/bin/llama-server -m model.gguf --numa shard -t <all cores>
```

See [Tips](#tips-for-all-numa-modes) for more options.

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

![Memory per NUMA node with --numa shard](images/numa-shard-memory.svg)

*Qwen3.6-35B-A3B Q4_K_M on two nodes, `-c 16384`, steady state after the benchmark requests:
process pages per node, including the KV cache and, on node 0, the compute buffers.*

| `--numa shard` compared with | Token generation | Prompt processing (PP) | Memory |
|---|---|---|---|
| `--numa isolate` (one node) | 1.5–1.8× | 1.4–1.9× | 1.06–1.37× |
| `--numa distribute` (both nodes, one copy) | 1.5–2.2× | 1.01–1.19× | 1.03–1.06× on large MoE models, up to 1.37× on small ones |
| `--numa mirror` | 0.97–1.02× | 1.00–1.10× | 0.54–0.62×, small models up to 0.79× |

It also runs models that are too large to mirror: 1.5–1.9× as fast as `distribute` in generation and 1.11–1.19× in PP (see [Benchmarks](#benchmarks), 11 models).

<a name="numa-tp"></a>

<details>
<summary><h3>NUMA tensor parallelism (experimental)</h3></summary>

Only in [`feature/numa-tp`](https://github.com/eukhlg/ik_llama.cpp/tree/feature/numa-tp), which includes upstream `main` of 29 December 2026.

## Features
- **Two ranks:** each node has half of the threads, a part of every large weight, its own attention heads and its own half of the KV cache.
- **Sums in shared memory:** after every attention and FFN block the partial results of both nodes are added directly in shared memory, by the threads that own the rows.
- **MTP and the recurrent layers are split too,** also the output layers. The choice of the experts is computed on both nodes.
- **Short ways between graphs:** the thread that starts a graph is itself a worker of node 0, and the first thread of node 1 stays awake for up to 5 ms after a graph. So usually nothing has to be woken up between two tokens.

## How to use it
- Needs Linux, OpenMP, exactly two NUMA nodes and flash attention (`-fa on`).
- Supported models: Qwen3, Qwen3-MoE and Qwen3.5/3.6-MoE.
- Not supported: GPUs and RPC, `--mlock`, tensor overrides, `-muge`, and files with interleaved types (`_R4`, `_R8`, ...). Use `-rtr` with the plain types instead.
- The numbers are added in a different order than in the other modes, so the text can differ from them after long prompts. This is rounding, not an error.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_NUMA_SHARD=ON
cmake --build build --config Release -j$(nproc)

./build/bin/llama-server -m model.gguf --numa tp -fa on -rtr -t <all cores>
```

</details>

`--numa tp` runs the model as two halves, one per node, instead of splitting every matrix multiplication:

- **Each node computes its own attention heads and its own slices of the FFN,** with its own work buffers, so the activations are node-local too. In `shard` both nodes read one shared copy of them.
- **The KV cache is split instead of copied:** each node keeps only the part of its own heads.
- **The price is a sum after every block,** a new start of the threads for every part of the graph, and a graph with twice as many nodes, which takes longer to build.

| `--numa tp` compared with `--numa shard` | Token generation | Prompt processing (PP) | Memory |
|---|---|---|---|
| Qwen3.6-35B-A3B (MoE), MTP | about the same (+0.7%) | +6.9% (1.2k tokens) | −1.0 GiB (23.7 → 22.6) |
| Qwen3.6-35B-A3B (MoE), no MTP | about the same (+0.3%) | | −1.0 GiB (22.4 → 21.4) |
| Qwen3 32B (dense) * | +1.9%, +5.6% after 7.5k tokens | +12.1% (7.5k tokens) | −8.1 GiB (37.7 → 29.6) |
| Qwen3.5-122B-A10B (MoE), no MTP * | about the same (+0.7%, +0.9% after 7.8k tokens) | +6.6% (7.5k tokens) | −0.6 GiB |
| Qwen3.5-122B-A10B (MoE), MTP * | −2% to −3% | +6.0% (7.5k tokens) | −0.4 GiB |


So `tp` is worth it for dense models. On Qwen3.6-35B-A3B it is now as fast as `shard` in generation, faster in PP and needs less memory. `shard` stays the safe choice: it runs more models and is part of upstream.

**What made `tp` faster on MoE models** (Qwen3.6-35B-A3B)

| Change | Generation, MTP | Generation, no MTP | PP, 2k tokens |
|---|---:|---:|---:|
| Node 0 runs on the calling thread, and node 1 stays awake between graphs | +3.7% | +1.2% | 0% |
| Delta-net split between all threads, not by whole heads (as [#3224](https://github.com/ikawrakow/ik_llama.cpp/pull/3224) does for `shard`) | +1.0% | +0.4% (noise) | +2.1% |

**Where the time goes now**

One verification of a draft (4 tokens) takes 42.7 ms with `shard` and 40.9 ms with `tp`:

| Per verification, compared with `shard` | ms |
|---|---:|
| Choosing the experts, which both nodes compute completely | +0.5 |
| Sums | +0.3 |
| Starting and ending the threads for every part of the graph | +0.3 |
| Copies, and the time the nodes need to meet | +0.1 |
| All other operations | −3.0 |

- **Outside of the graphs** `tp` loses another 0.7 ms per step (draft, verification and update), because its graphs take longer to build and allocate. That takes back a part of the gain.
- **With changing draft lengths** more graphs have to be built again, so on ordinary text with MTP `tp` can still be a few percent slower than `shard`.
- **Prompts and dense models gain most,** because their graphs are large: the fixed costs hardly count.

### Tips for all NUMA modes

- In Docker, add `--cap-add SYS_NICE`. Without it, memory can't be bound to a node.
- Turn off kernel NUMA balancing: `echo 0 | sudo tee /proc/sys/kernel/numa_balancing`.
- Try a few `-t` values: generation can be fastest below the full core count.
- The threads are placed on the nodes automatically. To choose the CPUs yourself, use `-cr <cpus>`: it pins thread *i* to the *i*-th listed CPU. List node 0's CPUs first, then node 1's (e.g. `-cr 0-23`).
- For Qwen3.5 / Qwen3.6 MoE with MTP, add `-rtr -mtprot iq4_xs -ub 1024 --spec-type mtp:n_max=3,p_min=0.75`. `-ub 1024` makes prompt processing 8–9% faster at 4k–8k tokens.
<a name="General improvements"></a>

<details>
<summary><h3>General improvements</h3></summary>

These do not depend on NUMA.

| Pull request | Status | What it does | Measured gain in generation (TG) or prompts (PP), Qwen3.6-35B-A3B |
|---|---|---|---|
| [#3003](https://github.com/ikawrakow/ik_llama.cpp/pull/3003) | merged | correct memory layout for the convolution of recurrent layers | — |
| [#3005](https://github.com/ikawrakow/ik_llama.cpp/pull/3005) | merged | flash attention for 2–7 tokens on all threads: 7–22% faster at 0.5k–14k tokens of context | TG +9 to +18% up to 7k tokens of context, +68% at 14k (MTP, 2 draft tokens) |
| [#3006](https://github.com/ikawrakow/ik_llama.cpp/pull/3006) | merged | restore the recurrent state on all threads after a rejected draft: 2.2 instead of 5.1 ms | TG +5.7% at temperature 0, +4.2% at 0.7 (MTP), measured together with faster sampling |
| [#3127](https://github.com/ikawrakow/ik_llama.cpp/pull/3127) | merged | results of the fused up/gate no longer depend on the number of threads | no measurable change |
| [#3197](https://github.com/ikawrakow/ik_llama.cpp/pull/3197) | merged | free the memory of the requantized MTP output layer | — |
| [#3344](https://github.com/ikawrakow/ik_llama.cpp/pull/3344) | merged | pick the token with SIMD at temperature 0 | TG +1.6 to +1.8% with MTP, +1.0% without |
| [#3007](https://github.com/ikawrakow/ik_llama.cpp/pull/3007) | in review, already in `production` | sampling with top-k, or with repetition penalties at temperature 0, no longer lists the whole vocabulary for every token: +2.7% generation speed on Qwen3.6-35B-A3B with MTP at temperature 0.7 | TG +2.7% |
| [`pr/iqk-k-blocking`](https://github.com/eukhlg/ik_llama.cpp/tree/pr/iqk-k-blocking) | not opened yet | faster prompts on AVX-512: +1 to +5% | PP +1.1 to +1.4%; Qwen3 32B: +2.2 to +5.2% |

</details>

---

## Diagnostics

Opt-in tools used to find and verify the changes above. They are in [`feature/instrumentation`](https://github.com/eukhlg/ik_llama.cpp/tree/feature/instrumentation), which is upstream `main` plus the tools, and need a build with `-DGGML_INSTRUMENTATION=ON`. Without this option the code is the same as in `main`.

To measure another branch, merge the tools into a copy of it. This works without conflicts for `main`, `production`, `feature/numa-mirror` and `feature/numa-tp`:

```bash
git switch -c measure feature/numa-tp
git merge feature/instrumentation

cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_NUMA_SHARD=ON -DGGML_INSTRUMENTATION=ON
cmake --build build --config Release -j$(nproc)

LLAMA_DECODE_PROFILE=1 ./build/bin/llama-server -m model.gguf --numa tp -rtr -t <all cores>
```

| Tool | What it reports |
|---|---|
| `LLAMA_DECODE_STATS=1` | Per server request: time of the steps of `llama_decode` (building and allocating the graph, inputs, computing, copying the outputs), separately for prompt, single tokens, verification of drafts and the MTP graphs. Also sampling (candidates, penalties, rest), draft tokens, restore of the recurrent state, and drafted and accepted tokens |
| `LLAMA_DECODE_PROFILE=1` | The same, and the time inside the graphs by kind of operation: attention, delta-net, experts, FFN, output and others, with the number of multiplications. Also the start and end of the threads, and what is left (`dispatch`). Verifications are also listed by number of tokens. `2` also lists every node of a layer |
| `LLAMA_DECODE_ZERO=1` | With the profile: also lists the kinds of operations that did not occur, like the sums of `tp` in the other modes |
| `GGML_NUMA_BARRIER_STATS=<N>` | Every N graphs: how the time of the threads splits into compute, waiting for slower threads and the barrier itself, by operation and by thread. `req` reports after every server request. Works in every NUMA mode, for graphs of up to 32 tokens |
| `GGML_NUMA_BARRIER_TRACE=<N>` | With the barrier statistics: every N-th graph by operation, shape and weight type, with the thread that arrives last, and how much of the time the nodes wait for each other |
| `GGML_GRAPH_STATS=1` | Once per graph size: number of nodes per operation and the most frequent pairs of consecutive operations (fusion candidates) |
| `llama-kbench` | Speed of the matrix multiplications alone, with the shapes and types of a model and the weights in memory or in L3. `--numa shard` runs it as the server does, `--model` takes the shapes and types from a GGUF, `--cpu-orders` repeats each case with other orders of the CPUs |

Use one tool per run: the profile and the barrier statistics would measure each other. For speed comparisons, use a build without the option.

**Profile with `--numa tp`:** both nodes compute at the same time, and at every sum the faster one waits for the slower one. The profile follows the node that arrives last (the critical path), so the times add up to the real time of the graph and can be compared with the other modes. `rank0` and `rank1` show the time of each node, and `tp_reduce`, `tp_copy` and `tp_sync` the sums, the copies and the meeting of the nodes.

## Benchmarks

Measured with `cpu-opt` in December 2026. The merged code is as fast: on Qwen3.6-35B-A3B, generation of `shard` in upstream `main` and of `mirror` in `feature/numa-mirror` is within 1.5% of `cpu-opt`. Results of `--numa tp` are in its [section](#numa-tp) above.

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