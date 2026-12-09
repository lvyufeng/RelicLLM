# Qwen4-35B-A3B: TP2 design and measurements

This is the engineering record behind the [Qwen4-35B-A3B model guide](../models/qwen4-35b-a3b.md).
The live results are single observations of the real ModelOpt checkpoint on the NVLink-connected
2080 Ti pair in that guide. The SM75 probe numbers are synthetic, single-layer timings; the
prefill A/B changes only how selected K/V reaches the device. The 1M memory budget is a calculation,
not a measurement of four full-window requests.

## Runtime layout

The formal `qwen4_moe` / `qwen4_moe_text` checkpoint uses `qwen4_exp`, but the packed ModelOpt
path is not the older Qwen3.8-Flash-Next host-expert path. Each TP2 rank owns 128 of the 256 routed
experts in each of 40 text layers (`expert_id % 2 == rank`). Codes stay packed as two E2M1 weights
per byte, with one FP8 E4M3 scale per 16 weights and an FP32 global weight scale per projection.
The `relic-core` W4A16 rows kernel decodes weights in the dot product without quantizing the
activations to FP4. `POCKETLLM_QWEN4_NVFP4_EXACT_FAST=1` selects the register-decoding variant, not
native FP4 tensor cores. The non-bit-exact grouped FP16 prefill prototype is not used here.

One scheduler orders prefill spans and decode rows for up to four live requests. Rank 0 sends an
ordered tick to both ranks; Gloo carries control messages and NCCL handles tensor collectives.
The ranks pack the shared projections and expert calls while advancing each lane's own 30
GatedDeltaNet recurrent and convolution states, 10 QSA caches, and PLE convolution and n-gram token
history. Finishing a lane releases its mutable state. The ~19.07 GiB FP8 Engram weight table is
read-only and file-backed; both ranks map the same data, rather than copying one table per rank
or request. Looked-up Engram rows pass through a pinned PyTorch gather buffer; the pageable K/V
arena is separate. Sharing weights and the absolute RoPE tables does not share any request prefix.

## Full-history QSA with bounded staging

- **Store K/V once.** Every written K/V row is BF16 in a request-owned, append-only, pageable
  host arena for that lane, layer and rank. Pages are touched as the prompt and decode advance.
  The GPU keeps the compact model-precision index: one pooled key per complete group of four
  positions, and at most three raw index keys for the incomplete group. RoPE uses absolute
  positions; chunking does not restart the position counter.
- **Rank exactly, not approximately.** When the visible prefix exceeds the native budget, every
  causally visible complete group is a candidate. The rank scores the candidates in FP32 tiles
  (dot product, ReLU per index head, then sum), keeping higher scores and breaking ties by lower
  absolute group ID. The native 2,048-position budget covers 512 complete groups, plus up to three
  raw positions from the incomplete tail. There is no sliding window, truncation, cross-request
  prefix reuse, or reduction of the checkpoint's selection budget.
- **Move only what is needed.** Sparse staging gathers a deduplicated union of selected BF16
  rows for a score tile, then restores query-local selection order in smaller attention tiles.
  `POCKETLLM_QWEN4_PREFILL_KV_STAGE_MIB=1024` also permits a temporary contiguous K/V mirror on the
  GPU for one lane and one QSA layer at a time during wide prefill. It is used only when the span
  is at least 1,024 rows, the live prefix fits the cap, and sampled unions favor the copy. Set the
  cap to `0` for selected-only staging. On mirror allocation failure the sparse path remains
  available. The host is authoritative in both arms; the mirror changes transport, not candidate
  ranking, masking, or attention inputs.

Prefill still has quadratic index-scoring work in prompt length: each query above the budget scores
all visible complete groups. Bounded tiles avoid a full prompt-square score allocation; the mirror
can avoid re-gathering overlapping K/V unions, but neither changes the number of candidate groups.
Decode also scans a longer index at a longer context, even though each query fetches only its
selected K/V rows.

## Four-lane capacity budget

For 1,048,576 positions per lane and ten QSA layers, with one KV head per TP2 rank:

| Component | Budget | Basis |
| --- | ---: | --- |
| Host BF16 K/V | 40 GiB per rank, **80 GiB total** | 1,024 B per position per layer per rank (`2 × 256 × 2 B` for K and V), four lanes |
| Compact device index | ~2.5 GiB per rank | One 128-component BF16 key per group of four positions, four lanes and ten layers, plus a small raw tail |
| Absolute RoPE tables | 0.25 GiB per rank | BF16 cosine and sine for 64 rotary dimensions, shared by all layers and lanes on that rank |
| Packed routed experts | 8.44 GiB per rank | Measured resident bank, independent of context |
| FP8 Engram table | ~19.07 GiB shared host backing | File-backed table, not duplicated for each request |

The first three rows are sizing estimates, not observed peaks at four times 1M. Budget separately for
other weights, recurrent/conv state, temporary staging (including the optional mirror), collectives,
and CUDA context and allocator overhead. Do not add the two ranks' RSS figures as if the file-backed
Engram pages were private memory.

## Live checkpoint evidence

The short smoke compared isolated and concurrent streams on one server, then the 8K and 64K
qualifiers ran on that server (loopback port `49681`). The 256K qualifier used a fresh server
(port `44735`) with the same expert kernel, prefill cap and chunk size. Prefix reuse was disabled.
None of these runs compares the NVFP4 checkpoint to upstream BF16.

| Workload | Live result |
| --- | --- |
| Short packed vs. isolated | Prompt lengths 39 / 36 / 34 / 38; output usage 20 / 17 / 32 / 12. All four lanes matched on text, visible SSE token IDs and terminal usage. 9 width-four decode ticks. |
| Four 8K lanes (8,192 positions each) | **Functional and exact boundary pass.** Each lane returned 8,128 prompt + 64 output tokens and finished by length. 12/12 retrieval codes in order; no foreign lane codes. 60 width-four decode ticks; the latest tick's minimum written position count was 8,188. |
| Four 64K lanes (65,536 positions each) | **Functional and exact boundary pass.** Each lane returned 65,472 prompt + 64 output tokens and finished by length. 12/12 retrieval codes in order; no foreign lane codes. 60 width-four decode ticks; the latest tick's minimum written position count was 65,532. |
| Four 256K lanes (262,144 positions each) | **Functional and exact boundary pass.** Each lane returned 262,080 prompt + 64 output tokens and finished by length. 12/12 retrieval codes in order; no foreign lane codes. 60 width-four decode ticks; the latest tick's minimum written position count was 262,140. |
| Four 512K lanes (524,288 positions each) | In progress after the 256K pass; no completed measurement in this record. |
| Four 1M lanes (1,048,576 positions each) | Not measured end to end. |

| Workload | Client batch wall | Client TTFT across lanes | Per-lane token-event gap p50 | Allocated GPU peak, ranks 0 / 1 | Reserved GPU peak, ranks 0 / 1 | Peak host K/V per rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four 8K lanes | 167.346 s | ~121–138 s | ~0.471 s | 12.415 / 12.407 GiB | 12.723 / 12.703 GiB | ~0.312 GiB |
| Four 64K lanes | 1,080.851 s | ~1,038–1,056 s | ~0.395 s | 12.575 / 12.567 GiB | 13.646 / 13.627 GiB | ~2.50 GiB |
| Four 256K lanes | 4,709.210 s | ~4,659–4,680 s | ~0.454 s | 13.237 / 13.229 GiB | 21.133 / 21.113 GiB | ~10.00 GiB |

Batch wall time runs from the first POST send to the last stream end. Divide prompt tokens by the
sum of active prefill times for the prefill rate. The per-lane decode rate uses the 63 tokens after
the first sample and the server's elapsed time from first to last sample, including other lanes'
interleaved prefill when present. The full-wall output rate divides all 256 sampled tokens by the
batch wall time; it includes prefill and must not be read as a decode rate.

| Context per lane | Prefill (prompt tokens/s) | Decode (tokens/s per lane, range) | Output tokens/s over full wall time |
| --- | ---: | ---: | ---: |
| 8K | 237.20 | 1.39–2.15 | 1.5298 |
| 64K | 248.25 | 1.51–2.55 | 0.2369 |
| 256K | 224.10 | 1.31–2.18 | 0.0544 |

Token-event gaps in the first table additionally include buffering and transport.
Both ranks held **8.44 GiB** of packed expert weights with zero staging. The last output token
is sampled, not written to the cache. Exact terminal usage and the latest width-four tick
therefore prove different things: each lane consumed its full request budget, and all four
lanes decoded together past their prompts.

The GPU figures are CUDA allocator high-water marks. At 256K, reserved bytes approached the
card limit while allocated bytes stayed much lower; driver-free memory increased again during
prefill. This is consistent with allocator reuse and reclamation across differently sized
prefix copies, not a measurement of a persistent mirror or a guarantee of longer-window headroom.

A functional pass requires correct retrieval and packed decode. An exact-context pass also
requires exact terminal input-plus-output usage on all four lanes. The 8K, 64K, and 256K runs
met the exact boundary, although those invocations did not require it. Rechecking the recorded
per-rank counters against the formal geometry gave:

| Context per lane | D2H K/V payload per rank | Scored query/group pairs per rank |
| --- | ---: | ---: |
| 8K | 335,503,360 B | 315,463,040 |
| 64K | 2,684,313,600 B | 21,463,356,800 |
| 256K | 10,737,377,280 B | 343,615,395,200 |

Both ranks returned to zero live K/V, mapped K/V and index bytes. Copy counts measure software
payload, not PCIe traffic. Score counts include candidates computed before causal masking in
each 32-query tile. With 64 output tokens and the same 1,024-token prefill chunks, the longer
runs have these **acceptance targets per rank**, not completed measurements:

| Context per lane | D2H K/V payload target | Scored query/group pair target |
| --- | ---: | ---: |
| 512K | 21,474,795,520 B | 1,374,446,867,840 |
| 1M | 42,949,632,000 B | 5,497,694,115,200 |

The [evidence bundle](<https://github.com/lvyufeng/RelicLLM/tree/master/tests/data/qwen4_exp/tp2-sm75-20261204>)
contains the 8K, 64K, and 256K qualifier reports, the short serving comparison, and a manifest with
checkpoint, tokenizer, launch and build metadata. The source was a worktree based on `4eba1811`,
not a release from that unmodified commit.

## Synthetic SM75 QSA probe

One `sm_75` GPU, one layer with TP2-local shapes (eight query heads, one KV head), BF16,
synthetically filled history, native index budget. The 1M case reserves an in-range suffix for
appending the queries. No historical token forward, other layers, TP collectives, model generation,
or HTTP is timed. The following sums use synchronized per-lane wall-time medians, one warmup and
two timed samples per lane/span. Attribution is a separate replay of one tile, not a complete
breakdown of each forward.

| Synthetic work near 1M history per lane, selected-only staging | Sum of four lane medians | Phase replay, sum across lanes |
| --- | ---: | --- |
| Decode: 1 new row × 4 lanes | 47.32 ms | 33.23 ms for selection |
| Late prefill: 32 new rows × 4 lanes | 195.96 ms | 132.29 ms for sparse staging and materialization |

The evidence bundle contains the four-lane synthetic samples and the separate **one-lane** A/B.
With 1,024 late prefill rows, the capped mirror and selected-only staging produced bit-equal
outputs on the checked samples:

| Synthetic history | Selected-only | With 1,024 MiB cap |
| --- | ---: | ---: |
| 8K | ~399 ms | ~251 ms |
| 64K | ~852 ms | ~311 ms |
| 256K | ~1,112 ms | ~432 ms |
| 1M | ~1,316 ms | ~666 ms |

These are one-layer timings at late positions, not full-model speeds or time to prefill the named
history. Do not extrapolate end-to-end throughput from them.

## Performance gaps

The speed targets are **over 1,000 prompt tokens/s and at least 100 decode tokens/s on one
exclusive lane**. Measure them separately from four-lane capacity. The isolated short smoke
(34–39 prompt tokens) produced 4.65–4.71 decode tokens/s after first sample. It is already about
21 times slower than the 10 ms/token target, even before a query needs full index scoring. The
237–248 prompt tokens/s at 8K–64K above measure active prefill slots inside the four-request run,
not exclusive benchmarks. They take 4.1–4.3 s per 1,024 prompt tokens versus a target of less than
1.024 s. There is no exclusive 8K or 64K throughput result yet.

- **Prefill at short context: price expert weight reuse first.** A 1,024-row chunk has about
  4,096 owned routes per rank if routes balance across TP2: an average of 32 rows per local
  expert. The resident W4A16 kernel assigns thread blocks by input row, so its work does not
  explicitly share unpacked weights across rows for the same expert. That does not imply 32
  DRAM reads or a 32-fold speedup. Turing has FP16 but no BF16 tensor cores. Grouped FP16 is a
  separate arithmetic candidate; it changes accumulation and intermediate rounding.
- **Prefill at long context: score all visible groups and account for transport.** Both ranks
  score the same full candidate range. The reference widens an index page to FP32 each time
  another 32-query tile visits it. At 256K, the reported H2D K/V payload was 1.83 TB per rank,
  of which 1.37 TB (~75%) was temporary contiguous mirrors. That is a byte share, not a time
  share. The mirror helps the single-layer canary, but removing redundant copies and reducing
  the work per scored pair matter more as position increases. If all eligible spans still mirror
  at 1M, one lane transfers about 5.49 TB of mirrors per rank: a mean of 5.24 MB per prompt token,
  rising to 10.48 MB on the last full 1,024-row span. At the [historical pinned-copy rate](../performance/qwen4_exp_performance.md#hardware-roofs)
  of 10.6 GiB/s, serialized copies alone would cost about 0.46 ms/token on average and 0.92 ms/token
  on that late span, versus a 1 ms/token speed budget. This is conditional arithmetic, not a measured
  rate for this pageable path or a bound for an overlapping implementation.
- **Decode at short context: measure the eager sequence of small operations.** GDN/QSA run
  lane-local calls even though the routed MoE and other stateless work use packed tokens. GDN
  repeatedly launches projections/conv/recurrence and copies state. Each QSA layer writes
  new K/V to host, returns selected IDs to host, gathers rows and stages them back to device.
  A faster index scan alone cannot explain or close the short-prompt gap.
- **Decode at long context: measure scoring and copy waits before blaming the link.** A full
  slot at 1M has about 640 MiB of BF16 index per rank across its ten QSA layers; the selected
  K/V payload is about 20 MiB per rank per token, before padding and remap. These are sizes,
  not timings. Compare QSA phases separately from the 80 layer collectives: time spent in a
  collective can include waiting for the slower rank, not just NVLink transfer.

After the capacity ladder releases the pair, take uninstrumented exclusive 8K and 64K references
on identical token IDs, checkpoint, kernels and prefill chunk size. Then take a separate brief
both-rank trace: split MoE, GDN/projections, QSA score/top-k, host gather and copies, and TP waits.
Keep traced latency separate from the speed samples. Use the same prompts and visible greedy IDs
for the A/B, and do not infer 1M performance from a short-window win.

## Reproduce the checks

Run these commands from the repository root in the pinned environment. For the HTTP probes, start
the server as in the [model guide](../models/qwen4-35b-a3b.md#run-it), wait for `/ready`, and keep it
idle except for the probe. Use the loopback address; do not expose the validation listener on all
interfaces. In the client shell, set `TOKENIZER` to the same pinned local directory. The qualifier reads
`tokenizer-compat/tokenizer.json` if present there, otherwise `tokenizer.json`, using the local
`tokenizers` package. Both probes send raw token lists to `/v1/completions` with `stream: true`,
read terminal usage and `[DONE]`, and omit `stream_options`.

The [short serving probe](<https://github.com/lvyufeng/RelicLLM/blob/master/tests/probe_qwen4_iteration_sm75.py>)
checks packed-versus-isolated parity. The
[four-lane qualifier](<https://github.com/lvyufeng/RelicLLM/blob/master/scripts/check_qwen4_four_lanes.py>)
checks exact prompt accounting, three retrieval codes per request, no foreign codes, packed decode
counters, and zero expert transfer deltas. Pass the server's `--prefill-chunk-tokens` to also check
both ranks' QSA write, full-history score, and release counters. Use a fresh output path for each run:

```bash
REPORTS=$(mktemp -d /tmp/relicllm-qwen4-check.XXXXXX)
PYTHONPATH=. python tests/probe_qwen4_iteration_sm75.py \
  --url http://127.0.0.1:8000 --model Qwen/Qwen4-35B-A3B \
  --tokenizer "$TOKENIZER" --max-tokens 32 --output "$REPORTS/short-smoke.json"

python scripts/check_qwen4_four_lanes.py \
  --url http://127.0.0.1:8000 --model Qwen/Qwen4-35B-A3B --tokenizer "$TOKENIZER" \
  --context 8K --max-new-tokens 64 --prefill-chunk-tokens 1024 \
  --timeout 7200 --require-full-context --output "$REPORTS/four-8K.json"
```

`--context` includes `--max-new-tokens`. For a long run, start a fresh dedicated server and set
an explicit wall-time deadline. For example, the 1M acceptance target is 1,048,512 submitted IDs
and 64 sampled tokens per lane. The 36-hour timeout below is a watchdog, not a measured runtime:

```bash
python scripts/check_qwen4_four_lanes.py \
  --url http://127.0.0.1:8000 --model Qwen/Qwen4-35B-A3B --tokenizer "$TOKENIZER" \
  --context 1M --max-new-tokens 64 --prefill-chunk-tokens 1024 \
  --min-width4-steps 32 --timeout 129600 --require-full-context \
  --output "$REPORTS/four-1M.json"
```

For the speed targets, use the separate
[serving benchmark](<https://github.com/lvyufeng/RelicLLM/blob/master/tests/bench_qwen4_tp2_serving.py>)
on an idle pair after the capacity runs. This client validates retrieval and exact usage and checks
that only one engine lane advances per measured request. First-to-last-sample decode excludes the
first sample from the token count; active prefill time is reported separately from client TTFT:

```bash
for context in 8K 64K; do
  PYTHONPATH=. python tests/bench_qwen4_tp2_serving.py \
    --url http://127.0.0.1:8000 --tokenizer "$TOKENIZER" --context "$context" \
    --max-new-tokens 64 --repeats 3 --timeout 3600 \
    --label reference-sm75-tp2 --output "$REPORTS/solo-$context.json"
done
```

An unmet speed target produces a nonzero exit and a report distinct from an invalid measurement.
Inspect `measurement_ok` before using a slower run as `--baseline` for exact visible-ID, text and
usage parity. Add `--four-lane` in a separate run to measure packing against isolated answers;
do not divide packed throughput to infer exclusive speed.

The deadline starts with the POST; it is not an inactivity timeout. Avoid shorter intermediary
proxy timeouts, and monitor `/metrics` with GETs, not competing inference requests. If abandoning
a run, send `DELETE /v1/requests/<request_id>` or stop the dedicated server. Closing an SSE socket
alone might not be noticed until the next write. On its own deadline the qualifier tries a
best-effort DELETE. Verify that requests, lanes, and cache reservations are idle before retrying.
A natural early EOS may pass retrieval but will fail `--require-full-context`.

Checkpoint-free tests cover the [checkpoint metadata and chat encoding](<https://github.com/lvyufeng/RelicLLM/blob/master/tests/test_qwen4_moe_release.py>),
[resident NVFP4 bank](<https://github.com/lvyufeng/RelicLLM/blob/master/tests/test_qwen4_exp_nvfp4_resident.py>),
[tiered QSA](<https://github.com/lvyufeng/RelicLLM/blob/master/tests/test_qwen4_tiered_qsa.py>), and
[packed serving](<https://github.com/lvyufeng/RelicLLM/blob/master/tests/test_qwen4_iteration_serving.py>).
The tiered QSA CPU test reads the first and last of 16 index pages from a final tile at position
1,048,576, using the 512-group budget and reduced tensor dimensions. The
[offline evidence test](<https://github.com/lvyufeng/RelicLLM/blob/master/tests/test_qwen4_tp2_evidence.py>)
checks artifact hashes and reruns the retrieval and TP2 counter checks on the saved reports. A
separate [HTTP contract test](<https://github.com/lvyufeng/RelicLLM/blob/master/tests/test_backend_contract.py>)
checks that four 1,048,512-ID requests reach a stub backend intact. These tests do not establish
full-model capacity or speed.
The [single-layer SM75 canary](<https://github.com/lvyufeng/RelicLLM/blob/master/tests/bench_qwen4_tiered_sm75.py>)
prints JSONL to stdout. Run it on a free card separately from the served qualifier:

```bash
python -m pytest -q tests/test_qwen4_moe_release.py tests/test_qwen4_exp_nvfp4_resident.py \
  tests/test_qwen4_tiered_qsa.py tests/test_qwen4_iteration_model.py \
  tests/test_qwen4_iteration_serving.py tests/test_scheduler_iteration.py \
  tests/test_check_qwen4_four_lanes.py

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
python tests/bench_qwen4_tiered_sm75.py --device cuda:0 --histories all \
  --lanes 4 --prefill-rows 32 --split --cpu-threads 6

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
python tests/bench_qwen4_tiered_sm75.py --device cuda:0 --histories 8K 64K 256K 1M \
  --lanes 1 --prefill-rows 1024 --prefix-mib 1024 --cpu-threads 10 --repeats 1
```

## Where the implementation lives

| Area | Source |
| --- | --- |
| Tick admission and per-rank state | [Iteration planner](<https://github.com/lvyufeng/RelicLLM/blob/master/relicllm/scheduler/iteration.py>), [Qwen4 driver](<https://github.com/lvyufeng/RelicLLM/blob/master/relicllm/backends/qwen4_iteration.py>) |
| Packed text trunk and layer-local history | [Qwen4 model](<https://github.com/lvyufeng/RelicLLM/blob/master/relicllm/models/qwen4_exp/model.py>) |
| Tiered host storage, index and selection | [QSA cache](<https://github.com/lvyufeng/RelicLLM/blob/master/relicllm/models/qwen4_exp/tiered_qsa.py>), [attention](<https://github.com/lvyufeng/RelicLLM/blob/master/relicllm/models/qwen4_exp/attention.py>) |
| Packed ModelOpt loading and W4A16 dispatch | [NVFP4 expert bank](<https://github.com/lvyufeng/RelicLLM/blob/master/relicllm/models/qwen4_exp/nvfp4_moe.py>) |
