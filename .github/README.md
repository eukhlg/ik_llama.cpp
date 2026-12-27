# ik_llama.cpp for servers with several CPU sockets

This is a fork of [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) for fast CPU inference on servers with more than one NUMA node. New features are developed here and sent upstream as pull requests.

The README of ik_llama.cpp itself, with supported models, quantization types and build instructions, is [here](../README.md).

## Branches

| Branch | What it is |
|---|---|
| `production` (this one) | upstream `main` plus the finished pull requests that are not merged yet |
| [`feature/numa-mirror`](https://github.com/eukhlg/ik_llama.cpp/tree/feature/numa-mirror) | `--numa mirror`: a full copy of the model on every NUMA node |
| [`feature/instrumentation`](https://github.com/eukhlg/ik_llama.cpp/tree/feature/instrumentation) | measurements for performance work: `llama_decode`, sampling, time by operation, barriers |
| [`cpu-opt`](https://github.com/eukhlg/ik_llama.cpp/tree/cpu-opt) | the old development branch, no longer updated |

`production` now has on top of upstream:

- [#3007](https://github.com/ikawrakow/ik_llama.cpp/pull/3007): sampling with top-k, or with repetition penalties at temperature 0, no longer lists the whole vocabulary for every token. +2.7% generation speed on Qwen3.6-35B-A3B with MTP at temperature 0.7.

## NUMA sharding

On a server with two sockets, the model weights are spread over the memory of both, so about half of the reads go through the slow link between the sockets. The second socket then often makes token generation slower instead of faster.

`--numa shard` splits every large weight matrix by rows. Each node keeps its half in its own memory, and its threads compute only these rows. Small weights and the KV cache are copied to both nodes. Large MoE models need only 3 to 6% more memory than one normal copy, smaller models up to 37% more.

![Memory per NUMA node with --numa shard](images/numa-shard-memory.svg)

*Qwen3.6-35B-A3B Q4_K_M, `-c 16384`: memory of the process on each node.*

### How to use it

It needs Linux and exactly two NUMA nodes, and it has to be enabled in the build:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_NUMA_SHARD=ON
cmake --build build --config Release -j$(nproc)

./build/bin/llama-server -m model.gguf --numa shard -t <cores of both sockets>
```

- Raise the limit of memory mappings. A large MoE model needs more than the default, and the server stops at startup if the limit is too low: `sudo sysctl -w vm.max_map_count=1048576`
- Turn off automatic NUMA balancing: `sudo sysctl -w kernel.numa_balancing=0`
- In Docker, add `--cap-add SYS_NICE`. Without it the memory can't be placed on a node.
- Try a few values of `-t`. Generation can be fastest with fewer threads than cores.
- For Qwen3.5 and Qwen3.6 MoE models with an MTP layer, start with `-rtr -mtprot iq4_xs -ub 1024 --spec-type mtp:n_max=2,p_min=0.75`

All modes of `--numa` are described [here](../examples/main/README.md).

### Speed and memory

`--numa distribute` uses both nodes with one normal copy of the model. In brackets: `shard` compared with it.

| Model | Generation `distribute` | Generation `shard` | 7k prompt `distribute` | 7k prompt `shard` | Memory `shard` |
|---|---:|---:|---:|---:|---:|
| Qwen3.5 0.8B | 63.4 | 125.2 (×1.97) | 1711 | 1765 (×1.03) | 1.8 GiB (×1.35) |
| Qwen3.5 2B | 33.8 | 62.1 (×1.84) | 1149 | 1189 (×1.03) | 3.2 GiB (×1.30) |
| Granite 3.1 MoE | 64.6 | 142.2 (×2.20) | 1111 | 1126 (×1.01) | 4.2 GiB (×1.37) |
| gpt-oss 20B | 17.5 | 35.4 (×2.02) | 451 | 455 (×1.01) | 15.9 GiB (×1.14) |
| Gemma 4 26B | 16.3 | 33.0 (×2.02) | 475 | 492 (×1.04) | 24.2 GiB (×1.22) |
| Inkling 2 mini | 12.0 | 24.5 (×2.04) | 248 | 276 (×1.11) | 23.7 GiB (×1.18) |
| Qwen3.6 35B-A3B (MTP) | 29.8 | 61.4 (×2.06) | 413 | 486 (×1.18) | 26.2 GiB (×1.06) |
| Qwen3.5 35B-A3B | 24.2 | 46.5 (×1.92) | 509 | 561 (×1.10) | 22.0 GiB (×1.06) |
| Qwen4 35B (MTP) | 23.5 | 43.4 (×1.85) | 298 | 344 (×1.15) | 40.2 GiB (×1.05) |
| Qwen3-Next 80B | 20.3 | 39.4 (×1.94) | 384 | 458 (×1.19) | 49.8 GiB (×1.03) |
| Qwen3.5 122B-A10B IQ3_XXS (MTP) | 13.4 | 20.5 (×1.53) | 192 | 214 (×1.11) | 52.3 GiB (×1.04) |

Speeds in tokens per second. 2x Xeon Gold 6326 in a VMware VM with 24 vCPU and 64 GB, 24 threads, temperature 0, `-c 16384 -rtr -ub 1024`, one start per mode, so differences under 2% are noise. Both modes gave the same text for every model.

These numbers are from December 2026 builds of `cpu-opt`. On Qwen3.6-35B-A3B, `shard` in upstream `main` was within 1.5% of `cpu-opt` for generation. The full tables, also with one node and `--numa mirror`, are in the [README of `cpu-opt`](https://github.com/eukhlg/ik_llama.cpp/blob/cpu-opt/README.md#benchmarks).

## Merged upstream

| Pull request | What it does |
|---|---|
| [#3134](https://github.com/ikawrakow/ik_llama.cpp/pull/3134), [#3194](https://github.com/ikawrakow/ik_llama.cpp/pull/3194) | `--numa shard` |
| [#3216](https://github.com/ikawrakow/ik_llama.cpp/pull/3216) | keep the CPU affinity of the process, better placement of the threads with `shard` |
| [#3224](https://github.com/ikawrakow/ik_llama.cpp/pull/3224) | even split of the delta-net between the threads with `shard` |
| [#3279](https://github.com/ikawrakow/ik_llama.cpp/pull/3279) | split of shared-index attention by query and head with `shard` |
| [#3344](https://github.com/ikawrakow/ik_llama.cpp/pull/3344) | pick the token with AVX2 at temperature 0 |
| [#3005](https://github.com/ikawrakow/ik_llama.cpp/pull/3005) | flash attention for 2 to 7 tokens on all threads |
| [#3006](https://github.com/ikawrakow/ik_llama.cpp/pull/3006) | restore the recurrent state on all threads after a rejected draft |
| [#3127](https://github.com/ikawrakow/ik_llama.cpp/pull/3127) | results of the fused up/gate no longer depend on the number of threads |
| [#3197](https://github.com/ikawrakow/ik_llama.cpp/pull/3197) | free the memory of the requantized MTP output layer |
| [#3003](https://github.com/ikawrakow/ik_llama.cpp/pull/3003) | correct memory layout for the convolution of recurrent layers |

In review: [#3313](https://github.com/ikawrakow/ik_llama.cpp/pull/3313) loads the weights directly to their NUMA node.
