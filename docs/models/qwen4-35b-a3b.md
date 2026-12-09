# Qwen4-35B-A3B

RelicLLM serves the RadixArk ModelOpt NVFP4 checkpoint of **Qwen4-35B-A3B** as a greedy text model.
The two ranks keep their packed routed experts on the GPUs and put each request's full-history K/V
in host RAM. This is the formal Qwen4 checkpoint, not the older
[Qwen3.8-Flash-Next](qwen3.8-flash-next.md) checkpoint that shares its backend.

- **Backend**: `--backend qwen4_exp`, using the packed `--expert-nvfp4` path.
- **Parallelism**: TP2, one process per GPU, with up to four independent request lanes.
- **Context**: 1,048,576 positions per lane configured, including output. Four independent lanes
  have passed end to end at 8K, 64K and 256K positions each; 1M is not yet qualified.
- **Validated on**: 2×RTX 2080 Ti 22 GiB (`sm_75`), physical GPUs 2 and 3, linked by NVLink (`NV2`).

## Overview

| Field | Value |
| --- | --- |
| Text stack | 40 layers: 30 GatedDeltaNet and 10 query-sparse attention (QSA), one QSA layer every fourth block |
| Hidden size / residual streams | 2,048 / 4 |
| QSA geometry | 16 query heads over 2 KV heads, head dim 256; 8 query heads and 1 KV head per rank |
| QSA selection | 2,048 positions from complete four-token groups (512 groups), plus up to 3 trailing positions |
| MoE | 256 routed experts, top-8 per token, plus a shared expert |
| Per-layer embedding (PLE) | One FP8 Engram table, shared through read-only file mappings |

The QSA layers retain every BF16 K/V row for the request, then select which rows to bring back to
GPU for attention. GatedDeltaNet recurrent/convolution state and the PLE convolution/hash history
are private to each lane. Packing decode rows together does not pool any of those histories.

## Run it

Use two local directories from these exact revisions:

| Input | Source | Revision |
| --- | --- | --- |
| `MODEL` | `RadixArk/Qwen4-35B-A3B-NVFP4` ModelOpt Safetensors | `7d83fac3c8f038eebf69d6373e332853fb5001a7` |
| `TOKENIZER` | Official `Qwen/Qwen4-35B-A3B` Python tokenizer and assets | `c06f0c19d9411aba77f8d5948f69ae825c7161cb` |

The reference environment uses Torch `2.9.1+cu128`, Transformers `4.57.1`, and `relic-core` at
`a955e76c62a6236779a7b4c46e3244f55f8b02df`, built for CUDA capability `7.5` with the CUDA 12.4
toolkit (driver `580.178.04`). Have that `relic-core` build installed before RelicLLM. The official
local tokenizer executes its pinned Python code and needs compatible `tiktoken`, `xgrammar`, and
`apache-tvm-ffi` packages in the same environment. Pass the official tokenizer directory, not just
a standalone tokenizer JSON, to the server.

```bash
MODEL=/path/to/Qwen4-35B-A3B-NVFP4
TOKENIZER=/path/to/Qwen4-35B-A3B-tokenizer

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3 \
POCKETLLM_QWEN4_NVFP4_EXACT_FAST=1 POCKETLLM_QWEN4_NVFP4_GROUPED_MIN_ROWS=0 \
POCKETLLM_QWEN4_PREFILL_KV_STAGE_MIB=1024 \
python -m relicllm serve \
  --model "$MODEL" --tokenizer-path "$TOKENIZER" --served-model-name Qwen/Qwen4-35B-A3B \
  --backend qwen4_exp --device cuda --tensor-parallel-size 2 \
  --tensor-parallel-master-addr 127.0.0.1 --max-batch-size 4 --enable-batching \
  --expert-nvfp4 --max-model-len 1048576 --prefill-chunk-tokens 1024 \
  --no-enable-prefix-caching --host 127.0.0.1 --port 8000 \
  --tensor-parallel-startup-timeout 600
```

With this visibility mask the ranks see `cuda:0` and `cuda:1`. Do not add `--device-ids` or set
`POCKETLLM_DEVICE_IDS`; `2,3` are the physical ordinals, not ordinals inside the mask. Keep both the
HTTP listener and the TP rendezvous on loopback for this local deployment.

When `/ready` returns HTTP 200, try a plain text chat request:

```bash
curl -fsS http://127.0.0.1:8000/ready
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen4-35B-A3B","messages":[{"role":"user","content":"Name three colors."}],"temperature":0,"max_tokens":32}'
```

For exact token accounting, send a single flat list of token IDs to `/v1/completions`. This bypasses
prompt encoding. In SSE mode, read `usage` from the terminal JSON event before `data: [DONE]`;
omit `stream_options` (in particular, do not ask for `stream_options.include_usage`).

```bash
curl -fsSN http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen4-35B-A3B","prompt":[588,11,1330],"temperature":0,"max_tokens":16,"stream":true}'
```

### Serving options

| Setting | Effect in this launch |
| --- | --- |
| `--max-batch-size 4 --enable-batching` | Admit up to four live lanes; packing is across requests, not four choices in one request. |
| `--max-model-len 1048576` | Per-lane prompt-plus-output budget. Over-limit requests are refused, not silently shortened. |
| `--prefill-chunk-tokens 1024` | Limits the number of prompt positions forwarded in one chunk, not the request's retained history. |
| `--expert-nvfp4` and `POCKETLLM_QWEN4_NVFP4_EXACT_FAST=1` | Keep the ModelOpt expert shard packed on each GPU and select the register-decoding W4A16 kernel. |
| `POCKETLLM_QWEN4_PREFILL_KV_STAGE_MIB=1024` | Allows a temporary GPU K/V copy for one prefill lane and layer; `0` uses only sparse staging. This is not prefix caching. |
| `--no-enable-prefix-caching` | Do not reuse work across requests. Repeated prompt tokens are forwarded again. |
| `--tensor-parallel-startup-timeout 600` | Seconds to wait for TP startup; not the client's completion deadline. |

### Qualification and tests

Use the [qualification commands](../architecture/qwen4_35b_a3b_tp2.md#reproduce-the-checks) on an
otherwise idle loopback listener. They compare four short streams with isolated runs and check
four-way retrieval and decode at a chosen context boundary. That section also has checkpoint-free
runtime tests and the single-layer SM75 probe; neither replaces the live checkpoint check.

## What is supported

| Capability | Status |
| --- | --- |
| OpenAI-compatible text chat and completions | Text only; the live probes used raw token-ID completions with SSE and terminal usage. |
| Concurrent requests | Up to four independent live lanes in the TP2 launch above. |
| Sampling | Greedy only (`temperature: 0`); no non-default sampling controls. |
| Full-history context | Native sparse selection over retained history, no sliding window, truncation, or cross-request prefix reuse. |
| MTP or other speculative decoding | Not supported on this path. |
| Vision, tool-call or reasoning-output parsing | Vision is not run; no tool-call or reasoning-output parser is claimed. |

## Performance

One live run per context on the pinned ModelOpt checkpoint and the two NVLink-connected cards.
The 8K and 64K qualifiers ran after the short smoke on the same server. The 256K run started a
fresh server from the same checkpoint. All used 1,024-token chunks and no prefix reuse.

| Workload | Result |
| --- | --- |
| Four short prompts, isolated vs. concurrent | Same output text, terminal usage and visible SSE token IDs on the same weights and route; 9 width-four decode ticks. |
| Four 8K lanes, each 8,128 input + 64 output tokens | Functional and exact boundary pass. 167.346 s batch wall time, TTFT about 121–138 s across lanes, per-lane token-event gap p50 about 0.471 s. |
| Four 64K lanes, each 65,472 input + 64 output tokens | Functional and exact boundary pass. 1,080.851 s batch wall time, TTFT about 1,038–1,056 s, per-lane token-event gap p50 about 0.395 s. |
| Four 256K lanes, each 262,080 input + 64 output tokens | Functional and exact boundary pass. 4,709.210 s batch wall time, TTFT about 4,659–4,680 s, per-lane token-event gap p50 about 0.454 s. |

Each qualifier recovered 12/12 codes in order without cross-lane codes and recorded 60 packed
width-four decode ticks. The minimum written positions at the last such tick were 8,188, 65,532,
and 262,140, respectively. Token-event gaps include scheduling and transport. The short parity
check is not an upstream BF16 comparison. See the
[served run record](../architecture/qwen4_35b_a3b_tp2.md#live-checkpoint-evidence) for evidence and the
status of longer windows.

## Hardware and memory

The test pair was GPU 2 (`82:00.0`) and GPU 3 (`83:00.0`), both on NUMA node 1, in a dual Intel Xeon
E5-2696 v4 host with 1 TiB RAM. Each rank held 8.44 GiB of packed routed experts, with zero expert
staging during inference. At 256K, the CUDA allocator peaked at **13.237 / 13.229 GiB allocated**
and **21.133 / 21.113 GiB reserved** (ranks 0 / 1), with about **10 GiB of live host K/V per rank**.
Reserved includes reusable allocator blocks; it is not a measure of live tensors.

The read-only FP8 Engram table is about 19.07 GiB on the host. For four 1M lanes, the calculated
budget is 80 GiB of host K/V across both ranks, about 2.5 GiB of GPU index and 0.25 GiB of absolute
RoPE tables per rank, before other weights, buffers and allocator overhead. This is a capacity
estimate, not observed full-model memory use.

## Known limitations

- **Long prefill remains expensive.** Exact causal index scoring grows quadratically with prompt
  length. Chunking bounds workspace, and the temporary K/V copy changes transport only.
- **The context flag is a limit, not a latency promise.** Four simultaneous lanes are verified
  through 256K. The 512K and 1M workloads still need end-to-end results; one-layer synthetic
  measurements do not establish larger-window service latency or throughput.
- **Text and greedy only.** Do not enable MTP or substitute a different checkpoint or tokenizer and
  assume these results carry over. There is no cross-request prefix reuse for repeated chat history.

## Where the detail is

- [TP2 design and measurements](../architecture/qwen4_35b_a3b_tp2.md) — the execution path, memory
  budget, live results, and standalone probes.
- [Benchmarking and reporting](../guides/benchmarking.md) — measurement and comparison conventions.
- [The support matrix](README.md) — runtime status for every model.
