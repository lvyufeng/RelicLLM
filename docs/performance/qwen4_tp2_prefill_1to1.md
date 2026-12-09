# Qwen4 NVFP4 prefill: paired TP2 measurements on SM75

A staged [stable-order QSA selector with a dense reader](#order-check-stable-selection-and-six-operator-controls) produced **identical 384 greedy IDs in two separate serving processes** at **4,322.84 and 4,333.74 input tok/s**. That is repeatability, not parity against the single archived cohort: **300 of the 384 original IDs match**, because prompts 1 and 3 matched in full while prompt 2 forked at position 5 and differed at 84 of its 128 positions. At the same positive prefill widths, saved vLLM AR measured **1.292538 s**, 3,168.96 tok/s. The 3,500 tok/s speed target has been reached experimentally; no changed configuration has passed the complete original-ID gate. Fresh original server processes then failed to reproduce their own archived IDs (see the [fork-state audit][fork-state]), so that gate is not attainable at prompt 2 position 5 or prompt 3 position 1 by any implementation, including the original itself. None of these reader or selector trials was promoted.

**Fresh runs of the 4,300 tok/s arm are not reproducible, and a real-prose test found a crash the random-ID study could not.** A control rerun of the staged snapshot through its own launch script measured **4,126.17** tok/s, and its prompt-3 sequence is one the original never emitted; the arm's own fresh runs span roughly 4,126–4,353 tok/s and disagree on prompts 1 and 3. The archived **4,322.84 / 4,333.74** therefore describe those two runs, not the configuration. Against that, three 4,096-token **real-prose** prompts from a Chinese novel produced coherent output on both configurations, and a 4,093-token prompt exposed a real defect: the dense reader accepted only row counts 64, 1984 and 2048 and raised on the 1983-row span, until a fallback kept the pinned sparse reader for unnamed spans. Ordinary generation is accepted on the prose evidence; the 384-ID gate stays unpassed and unrelaxed. See [the prose verification](#real-prose-a-crash-found-and-cleared) and [the outcome-set restatement](#acceptance-against-the-originals-own-outcomes).

## Workload and controls

Both stacks ran one request at a time on the same NVLinked RTX 2080 Ti pair (22 GiB per card, PCI `82:00.0` and `83:00.0`) and used the same [RadixArk ModelOpt NVFP4 checkpoint](<https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7>). The client sends token IDs at temperature zero, uses different prompts for successive requests, and verifies usage: 4,096 input tokens, zero cached tokens, and the requested completion length. RelicLLM was configured for a 1,048,576-token ceiling and vLLM for 524,288; neither ceiling was exercised. Random token IDs are a controlled performance input, not a natural-language accuracy test.

- **RelicLLM original:** BF16 activations, FP16 tensor-core projections, `NvFp4ExpertBank` grouped prefill with a 512 MiB scratch budget, tiered QSA and no speculation. The experiments use frozen working-tree snapshots based on `4eba1811479c4b76bf4a50af671a619c3bd90b1e`, not the pristine commit.
- **Reference:** [vLLM-2080Ti manager tag `v0.3.4-post1`](<https://github.com/weicj/vLLM-2080Ti-Definitive/tree/a7009b18fedbe0bbe69ff560c27bd4fd005cd066>), vLLM `v0.34.0` (`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`). The image is `vllm-2080ti:0.3.4-post1-vllm0.34.0`; image ID and repo digest use `sha256:70d49e19a084bf6c971dc4b43e92545914dc4abef9f935711044619fb2b4823d`. It uses FP16 activations, `modelopt_mixed`, Marlin NVFP4, `flashqla_legacy`, paged sparse QSA with E4M3 KV, and `FULL_DECODE_ONLY` graphs. The AR run has no draft model. The DFlash2 run uses seven draft tokens, greedy proposals, `TRITON_ATTN` and FP16 **draft** KV; the target KV remains FP8.

The [launch manifest][manifest] records the run IDs, flags, and the model, tokenizer, image and snapshot identifiers. The engines do not have identical intermediate dtypes or scheduling.

### Checkpoint and kernel check: routed FP4, not dense FP4

The [checkpoint audit][checkpoint] reconciles all **124,267 indexed tensors** against 11 safetensors headers in the [pinned mixed checkpoint](<https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/blob/7d83fac3c8f038eebf69d6373e332853fb5001a7/config.json>). All **30,720 packed `U8` weight tensors** are routed-expert gate/up/down matrices (40 layers × 256 experts × 3 projections). The audit found no invalid or nonpositive values among the 30,720 checked FP32 expert weight scales and no bitwise differences among the 10,240 gate/up scale pairs. Non-expert dense matrices are stored in BF16 and use FP16 cuBLAS GEMMs in the FP16 arms. The PLE embedding is the only separately FP8-quantized weight module; the expert FP8 group scales are not additional FP8 weight matrices. The checkpoint has no serialized KV scale tensors; the FP8 resident KV path here uses unit scales.

The [scoped kernel audit][linears] found no dense Marlin launches in all eleven combined/reference traces it checked. Every Marlin launch maps to routed MoE (80/card in the earlier single-span combined trace; 240/card in the eight RelicLLM replay traces and both reference traces). This is a checkpoint and launch audit, not a claim that every dense operation is a GEMM.

The router's FP16 gate projection and its **FP32 normalized top-eight coefficients** are distinct. The reference-style route path keeps the latter in FP32 into the Marlin consumer; the legacy path computes softmax in FP32 but narrows the selected coefficients to the logits dtype before consumption. Widening them later does not restore those bits. This precision change is not evidence that routing alone explains the generated-ID differences.

## Initial dataset: 4,096 input / 128 output

Profiling was off, with one warmup and three timed requests (seed `327166`). TTFT stops at the **first generated ID**, not the first visible text. All RelicLLM long runs use the same disposable adapter to expose every sampled ID, including byte fragments without visible text, and to prevent EOS stopping. vLLM returns token IDs and final usage in its stream; both stacks use the equivalent of `ignore_eos=true`. The client collected all 128 IDs and checked the completion count. The prefill rate divides 4,096 by the unrounded median TTFT; the decode rate is the median per-request rate between the first and last ID events. In this cohort the first event carries one ID in every run.

| Run | TTFT by prompt (s) | Median TTFT (s) | Prefill tok/s | Decode tok/s | Median wall (s) |
|---|---|---:|---:|---:|---:|
| RelicLLM original, 4096 cap | 4.173, 3.806, 3.776 | 3.806 | 1,076.3 | 6.55 | 23.217 |
| RelicLLM paged attention only, 4096 cap | 3.206, 3.167, 3.157 | 3.167 | 1,293.5 | 6.97 | 21.455 |
| RelicLLM Marlin only, BF16, 4096 cap | 3.843, 3.546, 3.525 | 3.546 | 1,155.2 | 4.67 | 30.722 |
| RelicLLM combined, BF16, 4096 cap | 1.650, 1.629, 1.613 | 1.629 | 2,514.7 | 5.90 | 23.180 |
| RelicLLM combined, FP16, 4096 cap | 1.524, 1.452, 1.499 | 1.499 | 2,732.8 | 4.99 | 26.920 |
| vLLM-2080Ti autoregressive, 2048 cap | 1.293, 1.291, 1.302 | 1.293 | 3,169.0 | 92.09 | 2.670 |
| vLLM-2080Ti DFlash2 / 7, 2048 cap | 1.389, 1.389, 1.394 | 1.389 | 2,948.3 | 430.71 | 1.684 |

The paged-only run changes the attention reader but retains the original selector, BF16 KV, MoE and GDN. Marlin-only enables routed NVFP4 Marlin and leaves paged attention/indexer, FP8 KV and FlashQLA off. Both combined runs enable Marlin, paged attention and its paged indexer, the unit-scale E4M3FN resident KV shadow and FlashQLA prefill. The FP16 run changes the activation dtype compared with combined BF16. These timings do not isolate individual contributions within the combined arm. Marlin-only improves median TTFT by 0.260 s but makes the full 128-token response slower than the original; combined FP16 has the lowest RelicLLM TTFT in this initial dataset and still makes the full response slower.

**Exact-output gate.** Each cell gives the first differing generated position (1-based); `—` means all 128 IDs match the original. The [offline audit][audit] also compares every pair of arms, including both reference variants.

| Compared to the original RelicLLM arm | Prompt 1 | Prompt 2 | Prompt 3 | Full responses equal |
|---|---:|---:|---:|---:|
| RelicLLM paged attention only | — | — | 3 | 2/3 |
| RelicLLM Marlin only | — | — | 3 | 2/3 |
| RelicLLM combined BF16 | — | 5 | 3 | 1/3 |
| RelicLLM combined FP16 | — | 5 | 3 | 1/3 |
| vLLM-2080Ti autoregressive | — | — | 1 | 2/3 |
| vLLM-2080Ti DFlash2 / 7 | — | 5 | 1 | 1/3 |

Combined BF16 and FP16 match one another on all three complete sequences, but that does not recover the original-output gate. Relative to vLLM AR, vLLM DFlash2 matches prompt 1 and differs first at positions 5 and 3 on prompts 2 and 3. The reference modes are not interchangeable token oracles for this workload.

## Initial dataset: 4,096 input / one output

A single non-streaming HTTP completion is the prefill proxy, **not** streamed TTFT. The untraced cohort uses two warmups and five timed requests (seed `4242`). The separate traced prompt uses seed `83721` and SHA-256 `58cf49b49138d9a901f5af61e65f3b66fda0df4d14a94dfb82be232170f6c99c`. Those inputs match across the initial and follow-up runs. The traced prompt is not one of the five timed prompts, so the traced-to-untraced difference is not a direct profiler-overhead measurement. These requests make one output token, with no subsequent decode token to measure; this client mode does not record the output ID.

| Run | Median untraced latency (s) | Prefill tok/s | Traced latency (s) | Positive worker spans (tokens) |
|---|---:|---:|---:|---|
| RelicLLM original, 4096 cap | 3.996 | 1,025.0 | 6.175 | 4096 |
| RelicLLM original, 2048 cap | 4.499 | 910.4 | 5.669 | 2048 → 2048 |
| RelicLLM paged attention only, 4096 cap | 3.302 | 1,240.4 | 3.717 | 4096 |
| vLLM-2080Ti DFlash2 / 7, 2048 cap | 1.381 | 2,966.0 | 1.461 | 2048 → 256 → 1792 |

Lowering only the original RelicLLM chunk cap to 2048 increases median untraced latency by 0.503 s. Equal caps did not result in equivalent schedules: the reference also ran two zero-token steps per rank after its three positive steps.

### Where the time goes

These are actual TP worker traces with Nsight Systems `2025.3.2.474` (`cuda,nvtx`, no sampling or context-switch tracing). Each GPU record matches a CUDA API call by serialized process and correlation ID, then the narrowest enclosing `q4:` range on that exact thread. A launch is counted once even when ranges nest. Kernel durations are **per-card sums** shown as ranges across ranks; they are neither sums across cards nor a decomposition of the untraced latency gap. Union-active time instead measures the covered intervals on a card, counting overlaps once. A running collective that is waiting for its peer still occupies such an interval.

| Per card, 4K/1 | RelicLLM 4096 | RelicLLM 2048 | RelicLLM paged-only 4096 | Reference DFlash2 |
|---|---:|---:|---:|---:|
| Kernel launches | 113,375–113,453 | 138,190–138,231 | 59,170–59,184 | 5,434 |
| Summed kernel duration (ms) | 2,261–3,101 | 2,512–2,676 | 2,278–2,332 | 1,428–1,430 |
| GPU wall span (ms) | 6,159 | 5,652 | 3,700 | 1,448 |
| Union-active kernels, copies and memsets (ms) | 2,295–3,135 | 2,547–2,710 | 2,289–2,343 | 1,430–1,432 |
| Idle within the observed span (ms) | 3,025–3,864 | 2,943–3,105 | 1,356–1,411 | 17–18 |
| QSA: launches / kernel ms | 85,060 / 692–702 | 85,740 / 704–707 | 30,920 / 824–858 | 760 / 732–741 |
| Routed MoE: launches / kernel ms | 24,541–24,619 / 730–734 | 44,850–44,891 / 1,074–1,088 | 24,476–24,490 / 730–748 | 960 / 197–200 |
| Hyper-connections: kernel ms | 245–248 | 255–256 | 248–249 | 133–134 |
| GDN including projections: kernel ms | 285–287 | 283–285 | 286–288 | 262–265 |

Every GPU record counted in the RelicLLM traces had a matching phase range. In the reference, 96 activities per card fell outside the annotations, accounting for about 4 ms of summed GPU duration. Individual durations can overlap, and collection changes CPU launch timing. The prefill-only table does not include a Marlin-only or combined trace.

**QSA: host dispatch and synchronization, not slow DMA.** The original 4096-cap run uses 32-query score tiles. Each rank runs ten QSA layers and stages 1,280 tiles. Its 3,880 QSA device-to-host copies per rank are 2,560 × 4 B, 1,280 × 8 B and 40 × 1 MiB. They use only **7.20–7.34 ms of GPU copy time**. The matched `cudaMemcpyAsync` host calls take **97–120 ms**; the 3,880 immediately following same-thread `cudaStreamSynchronize` calls take another **18.0–18.8 ms**. The inclusive host QSA ranges run **3.17–3.31 s** with **0.96–0.99 s** inside CUDA API calls. The reference QSA has no D2H or stream synchronization inside those ranges and spends **43–47 ms** in CUDA API intervals. Its paged sparse GQA kernel itself accounts for **687–695 ms** in 30 launches per card. RelicLLM paged-only removes the 3,840 scalar D2H copies per rank but retains the 40 K/V mirror copies. It cuts host QSA ranges to **1.07–1.12 s** while *increasing* summed QSA kernel time to 824–858 ms. Kernel totals alone would miss that improvement.

**MoE: unpack and slab work exceed GEMM.** The original stores 128 complete experts per rank (hidden width 2,048, intermediate width 512). It reads route bounds back to the CPU, plans slabs in Python, unpacks FP16 weights and runs batched GEMMs. In the 4096-cap trace the exclusive weight-unpack scope costs **336–339 ms/card**, the GEMM scope **165–166 ms**, and the remaining slab scope **217–223 ms**. With the 2048 cap those are **605–612 ms**, **225–228 ms**, and **233–237 ms**, respectively. Reference TP2 shards the intermediate width (256 experts, 256 intermediate channels per rank) and uses packed weights; its 240 Marlin launches account for **175–178 ms** of **197–200 ms** routed MoE time. These totals exclude routing and shared experts.

**NCCL: a rank arriving late is not a slow transfer.** In the original 4096-cap trace, all 80 all-reduces pair by step, layer, reduction phase and ordinal. For the largest pair, GPU 0's layer-1 attention all-reduce lasts **952.192 ms**. GPU 1 starts **951.734 ms** later, runs for **0.518 ms**, and finishes within **0.060 ms** of GPU 0. Across the 80 pairs the common intervals sum to **34.32 ms**; even that is not a bandwidth measurement. The late rank spent **1,059 ms** in the preceding PLE host range versus **109 ms** on the early rank, while PLE H2D DMA was about **0.8 ms** on each. The trace locates the upstream delay, but does not establish its host-side cause. The reference runs both NCCL FP16 rings and custom cross-device reductions; a dispatch preference alone does not identify which ran.

## Follow-up: combined FP16, one span versus a scheduler replay

The initial trace set did not include the combined candidate or an AR worker capture. The follow-up captures both and runs the same combined FP16 feature flags under a disposable 4K fixture that forces RelicLLM to replay the **observed DFlash2** positive spans, 2048 → 256 → 1792. The fixture is not a production scheduler implementation. The new **AR** capture instead shows **2048 → 64 → 1984** on each rank; both reference traces record two additional zero-token steps. The shared 2048 cap does not fix the schedule, and this replay is not an AR schedule match.

| 4K/1 run | Positive worker spans (tokens) | Median untraced HTTP latency (s) | Traced HTTP latency (s) |
|---|---|---:|---:|
| RelicLLM combined FP16, single span | 4096 | 1.401 | 1.415 |
| RelicLLM combined FP16, DFlash2-width replay | 2048 → 256 → 1792 | 1.836 | 1.848 |
| Reference DFlash2, initial capture | 2048 → 256 → 1792 | 1.381 | 1.461 |
| Reference AR, follow-up capture | 2048 → 64 → 1984 | 1.307 | 1.431 |

On the separate, untraced 4K/128 workload, replay TTFT by prompt was **2.053, 1.971, and 2.020 s** (median **2.020 s**, 2,027.8 prefill tok/s, 4.36 decode tok/s, median wall 31.122 s). Compared with combined FP16 single-span, the replay adds **0.521 s** to median 4K/128 TTFT and **0.435 s** to the median 4K/1 HTTP proxy. Its 128-ID output gate against original RelicLLM has first differences **`—, —, 2`**: the first two responses match, but 127 of 128 positions differ on the third. Against combined FP16 single-span, the first differences are **`—, 5, 2`**; 84 positions differ on prompt 2 and only one on prompt 3. The replay still fails the original-output gate. All eight long-run arms use the same three input SHAs.

### Why the reference widths differ

The [reference scheduler audit][scheduler] ties the observed spans to the pinned image's installed source and startup logs. Both runs use `mamba_cache_mode=align`, a 2,048-token budget, and the FlashQLA legacy GDN prefill backend. Startup reports an attention block of **2,112 tokens for AR** and **2,304 for DFlash2** to match the hybrid cache's attention and recurrent-state page geometry. The corresponding engine log reports the same value as the cache groups' least-common-multiple block size. These are observed values for the pinned configuration, not default block sizes or a formula for how speculation sets the block size.

In the archived `_mamba_block_aligned_split` path, a chunk can advance partway through a block that is larger than its budget; the next chunk stops at the block boundary. The installed mid-prefill checkpoint exporter requires the FlashInfer **GDN prefill** backend, not the logged FlashQLA legacy backend. With no cached tokens on the traced 4K request, replaying the helper with the logged block size `B` gives `2048 → (B − 2048) → (4096 − B)`: **2048 → 64 → 1984** for AR, **2048 → 256 → 1792** for DFlash2. A helper check without alignment gives **2048 → 2048**; that is not a measured server run. The two trailing zero-token scopes on each rank enclose no CUDA launches. They are not extra forward spans, even if already-enqueued GPU work overlaps them. The trace does not identify the exact reason for each empty call. RelicLLM's fixtures reproduce only the positive widths, not these scheduler or cache semantics.

### Follow-up worker phases

Figures are in milliseconds **on one card or its worker**, with a range across ranks rather than a sum of the two cards. Host worker/model values are unions of the corresponding **positive-span** NVTX intervals. They mark how long the CPU stayed inside those scopes, including blocking calls, not CPU compute cycles; asynchronous GPU work can continue afterward. GPU phase values are exclusive sums of kernel durations. GPU idle is the complement of the per-card interval union within its span. **Do not add host scopes, GPU phases, or idle gaps to estimate the HTTP difference.**

| Per card / worker, traced 4K/1 | RelicLLM single FP16 | RelicLLM replay FP16 | Reference DFlash2 | Reference AR |
|---|---:|---:|---:|---:|
| CPU positive worker scopes (ms) | 1,397 | 1,828–1,829 | 1,082 | 1,021–1,025 |
| CPU prefill model scopes (ms) | 1,393–1,394 | 1,791–1,792 | 1,060–1,062 | 992–1,002 |
| GPU wall / union-active / idle (ms) | 1,397 / 1,239 / 158 | 1,831 / 1,557–1,567 / 264–274 | 1,448 / 1,430–1,432 / 17–18 | 1,413–1,416 / 1,333–1,398 / 18–80 |
| All kernel launches / kernel ms | 4,286 / 1,233 | 13,076 / 1,551–1,561 | 5,434 / 1,428–1,430 | 5,335 / 1,329–1,394 |
| QSA launches / kernel ms | 720 / 450–456 | 1,970 / 700–715 | 760 / 732–741 | 770 / 644–645 |
| Routed MoE launches / kernel ms | 320 / 163–165 | 960 / 193–194 | 960 / 197–200 | 960 / 200 |
| GDN incl. projections: launches / kernel ms | 1,380 / 335–337 | 4,260 / 338–341 | 930 / 262–265 | 960 / 268–269 |
| Hyper-connections: launches / kernel ms | 1,040 / 193–195 | 3,440 / 206–207 | 1,379 / 133–134 | 1,299 / 132–133 |
| Router: launches / kernel ms | 280 / 9–10 | 880 / 12 | 160 / 5 | 160 / 4 |

In chronological positive-step order, the replay launches **4,271 / 4,530 / 4,275** kernels per card. The DFlash2 steps account for **1,693 / 1,888 / 1,766** and AR for **1,690 / 1,924 / 1,685**. Reference kernels launched outside step scopes are included in the per-card totals above, not these step counts.

- **QSA changes with both query count and prefix length.** The 256-row middle span is not an isolated 256-token prompt: it follows 2048 positions already computed by the same request, not a prefix-cache hit. Its QSA kernels alone total **178.6–178.7 ms** in the RelicLLM replay and **177.2–177.4 ms** in DFlash2. The AR trace's 64-row middle span totals **46.2–46.5 ms** in QSA and makes a different comparison. The rest of the same-width replay's QSA kernel time is close to DFlash2, but the single-span candidate is faster on this metric. Inclusive RelicLLM host QSA scopes are **1,022–1,045 ms** single and **983–1,016 ms** replay versus **116–119 ms** DFlash2 and **132–133 ms** AR. In our traces, the matched FP8 mirror D2H `cudaMemcpyAsync` calls alone spend **928–953 ms** on the host for 40 copies single-span and **806–842 ms** for 50 replay copies, while the GPU copies use just **2.0–2.1 ms** and **1.90 ms**, respectively. Neither reference trace has QSA D2H. These blocking host-call durations can include waiting on earlier queued work; they are not a DMA bandwidth or a standalone removable cost.
- **Routed MoE is already close at matched widths.** The replay executes 240 Marlin kernels per card at **175–177 ms** vs DFlash2's **175–178 ms**. AR also executes 240 at **177 ms** per card with its different widths. The single-span candidate uses just 80 Marlin launches at **146–149 ms**. The MoE comparison excludes shared experts and routing.
- **The GDN recurrent core alone does not account for the extra phase time.** The single-span run uses 30 `gdn_forward_kernel` launches at **173–175 ms**; the replay uses 90 at **173–175 ms**, DFlash2 90 at **170–173 ms**, and AR 90 at **175 ms**. The enclosing GDN phase is substantially wider in RelicLLM. HC remains above both references at either RelicLLM schedule, and the replay also spends more trace wall time with no observed GPU activity. These are leads for separate ablations, not causal shares of the end-to-end gap.

## Follow-up: HC and routing ablations, AR widths, and isolated FlashQLA

These six runs use the same three 4K/128 input hashes, warmup, and first-ID timing as the initial dataset. HC-only and route-only add just `POCKETLLM_QWEN4_HC_PREFILL=1` or `POCKETLLM_QWEN4_ROUTE_PREFILL=1`, respectively, to the earlier combined FP16 feature set; HC+route adds both. These additions are enabled only for prefill spans of at least 64 rows. The AR replay arms force **2048 → 64 → 1984** using a disposable scheduler fixture, with the combined paged path eligible from 64 rows; this is not the earlier **2048 → 256 → 1792** replay. The isolated FlashQLA arm uses the original BF16 configuration with only FlashQLA prefill added—not Marlin, paged attention/indexing, FP8 KV, HC or the new route path.

The two gate columns give the first differing generated position on each prompt, 1-based; `—` means all 128 IDs agree. The original BF16 arm is the acceptance gate. Comparing to earlier combined FP16 helps separate new changes from earlier differences, but does not replace that gate.

| Follow-up arm | Median TTFT (s) | Prefill tok/s | Decode tok/s | First differing ID vs original | First differing ID vs combined FP16 |
|---|---:|---:|---:|---|---|
| Combined FP16 + HC only | 1.406 | 2,913.8 | 4.77 | `— / 5 / 2` | `— / — / 2` |
| Combined FP16 + route only | 1.460 | 2,804.6 | 5.09 | `— / 5 / 2` | `— / — / 2` |
| Combined FP16 + HC and route | 1.450 | 2,825.0 | 4.94 | `— / 5 / 3` | `— / — / —` |
| Combined FP16, AR-width replay | 1.961 | 2,088.5 | 4.85 | `— / 5 / 2` | `— / — / 2` |
| Combined FP16 + HC and route, AR-width replay | 1.830 | 2,238.8 | 4.98 | `— / 5 / 3` | `— / — / —` |
| Original BF16 + FlashQLA only | 3.831 | 1,069.3 | 6.85 | `— / 5 / —` | `— / — / 3` |

HC-only has the lowest RelicLLM median in this set, **6.2% below** the earlier combined FP16 median, but one of the three prompts regresses. HC+route is **3.3% below** that median and reproduces all three combined FP16 sequences. The additions together improve AR-width replay by **0.132 s**, but the replay still takes **1.830 s** versus **1.450 s** for the corresponding single-span run. Even HC-only remains **8.8% slower** than the local AR reference median. FlashQLA in isolation does not improve median prefill TTFT over the original and changes output on one prompt. None of the six arms passes the original-output gate, and these single-run, three-prompt medians are not a basis for assuming the feature effects add.

## Follow-up: integrated FP16 prefill

All three arms use `--dtype half` and `--kv-cache-dtype fp8`, without the earlier `POCKETLLM_QWEN4_KV_FP8` override. They retain Marlin, paged QSA and its indexer, and FlashQLA. Prep-only adds `POCKETLLM_QWEN4_GDN_PREP_PREFILL=1`: two packed `[Q,K,V,Z]` and `[B,A]` projections, preparation from the raw gate logits after convolution, and sigmoid-gated RMSNorm. It does **not** replace RelicLLM's causal convolution with the reference operator. The integrated arms also enable HC, routing and `POCKETLLM_QWEN4_QSA_PACKED_PROJ=1`, which combines Q/gate, K, V and index Q/K into one prefill projection. The AR-width fixture forces 2048 → 64 → 1984 for this 4K input; it is not a production scheduler.

| Integrated follow-up, 4K/128 | Widths (tokens) | Median TTFT (s) | Prefill tok/s | Decode tok/s | First differing ID vs original |
|---|---|---:|---:|---:|---|
| GDN preparation only, added to combined FP16 | 4096 | 1.446834 | 2,831.01 | 4.94 | `— / 5 / 2` |
| Integrated FP16 | 4096 | 1.352578 | 3,028.29 | 5.29 | `— / 3 / 1` |
| Integrated FP16, AR-width replay | 2048 → 64 → 1984 | 1.791572 | 2,286.26 | 4.84 | `— / 5 / 1` |

Integrated single-span TTFT is **4.6% above** the earlier vLLM AR median, but the spans differ. At the observed AR widths the gap is **38.6%**. Matching the positive widths does not match the full scheduler or the arithmetic: the single-span and replay variants each reproduce only one of three original 128-ID sequences, and neither matches all three vLLM AR sequences. Median decode remains below both original RelicLLM (6.55 tok/s) and vLLM AR (92.09 tok/s).

The integrated AR-width worker trace confirms the three spans on each rank. Its separate 4K/1 HTTP proxy is **1.675 s** untraced and **1.700 s** traced, versus **1.307 s** and **1.431 s** for reference AR. The shorter untraced cohort uses a different set of prompt IDs than the 4K/128 cohort.

| Per card or worker, traced 4K/1 at AR widths | Integrated RelicLLM | Reference AR |
|---|---:|---:|
| Positive worker / prefill-model host scopes (ms) | 1,680–1,681 / 1,654–1,658 | 1,021–1,025 / 992–1,002 |
| GPU wall / union-active / idle (ms) | 1,683 / 1,332–1,424 / 259–351 | 1,413–1,416 / 1,333–1,398 / 18–80 |
| All kernel launches / kernel ms | 7,336 / 1,326–1,418 | 5,335 / 1,329–1,394 |
| QSA launches / kernel ms | 2,070 / 604–620 | 770 / 644–645 |
| GDN incl. projections: launches / kernel ms | 1,290 / 296–298 | 960 / 268–269 |
| Hyper-connections: launches / kernel ms | 1,283 / 130–131 | 1,299 / 132–133 |
| Router: launches / kernel ms | 280 / 6 | 160 / 4 |
| Routed MoE launches / kernel ms | 840 / 193–195 | 960 / 200 |

In this shape-matched trace, HC and routed MoE kernel time are close to the reference, and summed QSA kernel time is lower. The 64-row middle span alone has 2,608 RelicLLM launches versus 1,924 in the reference. RelicLLM still has 50 QSA mirror transfers per card: their matched host `cudaMemcpyAsync` calls take **801–814 ms**, while the actual D2H GPU intervals total **1.90–1.92 ms**; the reference has no QSA D2H. The host API calls can include waiting for work already queued. Neither those durations nor the per-card idle and kernel totals can be added to explain the end-to-end gap.

The PLE host ranges are another identifiable difference. At the three AR widths, RelicLLM spends **161 ms/rank** in PLE; about **156 ms** elapse before the first CUDA API in those ranges, and about **144 ms** of that interval have no observed GPU work in the same process. Its launch thread hashes the IDs and gathers FP8 rows across the host shards before starting H2D. The 8 MiB copy itself takes **0.82–0.83 ms/rank**. The pinned reference instead hashes IDs on device, reads rank-owned pinned host rows through a CUDA address on a side stream, combines raw bytes across ranks, and dequantizes. Its tagged forward and prefetch host ranges together are about **22–23 ms/rank**. The scopes cover different work: the reference UVA lookup itself takes about 2.9 ms of GPU time and need not appear as an explicit H2D copy. These observations justify testing a corresponding PLE path; they do not establish which part of the host gather accounts for all 156 ms or a predicted reduction in TTFT.

## Follow-up: GPU-only FP8 KV and reference index dispatch

All four arms build on integrated FP16 with explicit `--dtype half --kv-cache-dtype fp8`. `POCKETLLM_QWEN4_KV_GPU_ONLY=1` makes the FP8 device cache authoritative **only when the full request allocation fits**; larger requests retain the mirrored path. `POCKETLLM_QWEN4_QSA_REFERENCE_DISPATCH=1` runs score → persistent top-k → expansion even for spans within the token budget. In the AR replay's 64-row middle step, the prefix reaches 2,112 tokens (528 compressed groups); the FP32 logits stride is padded to 576, without reading padded K rows. The [dispatch audit][dispatch] confirms ten score and ten persistent top-k launches per card in each positive step of the resident trace, including the 2,048-token step where the previous index path skipped scoring and selection.

| Cache follow-up, 4K/128 | Widths (tokens) | Median TTFT (s) | Prefill tok/s | Decode tok/s | First differing ID vs original | First differing ID vs saved vLLM AR |
|---|---|---:|---:|---:|---|---|
| Reference index dispatch, with host mirror | 2048 → 64 → 1984 | 1.755488 | 2,333.25 | 4.99 | `— / 5 / —` | `— / 5 / 1` |
| GPU-only cache, prior index dispatch | 2048 → 64 → 1984 | 1.823783 | 2,245.88 | 5.04 | `— / 5 / 2` | `— / 5 / 1` |
| GPU-only cache + reference index dispatch | 2048 → 64 → 1984 | 1.816131 | 2,255.34 | 5.00 | `— / 5 / 1` | `— / 5 / 3` |
| GPU-only cache + reference index dispatch | 4096 | 1.283185 | 3,192.06 | 4.88 | `— / — / 2` | `— / — / 1` |

In this cache-only follow-up, the fastest arm at the reference widths **retains** the host mirror. Its 1.755488 s median is still **35.8% above** the saved vLLM AR median, and its second response differs from the original at ID 5. Neither GPU-only replay improves on the earlier integrated 1.791572 s median. The single-span GPU-only arm is 9.35 ms below saved AR by median and faster on two of the three paired prompts, but the two runtimes use different widths. Its third response first differs at ID 2 versus original RelicLLM (127 differing positions) and ID 1 versus saved AR. None of the four arms passes the original-output gate, and the single-span arm's 4.88 decode tok/s is below original RelicLLM's 6.55 and saved AR's 92.09.

The GPU-only AR-width capture uses both switches. The table compares **one card or worker at a time**; ranges are across TP ranks. These are separate worker and client measurements, not additive parts of request latency.

| 4K/1 at AR widths | Integrated FP16 with mirror | GPU-only + reference index dispatch |
|---|---:|---:|
| Median untraced HTTP / traced HTTP (s) | 1.675 / 1.700 | 1.726 / 1.804 |
| GPU wall / union-active / idle (ms) | 1,683 / 1,332–1,424 / 259–351 | 1,791 / 1,494–1,639 / 151–297 |
| All kernel launches / QSA kernel launches | 7,336 / 2,070 | 7,356 / 2,090 |
| QSA host NVTX scopes / CUDA API union (ms) | 960–971 / 822–835 | 383–420 / 302–347 |
| QSA D2H copies / bytes | 50 / 20,971,520 | 0 / 0 |
| Fused paged GQA kernel sum (ms; 30 launches each) | 554–569 | 712–717 |
| All QSA kernel durations summed (ms) | 604–620 | 766–772 |

The resident trace has no QSA D2H, and the [saved runtime counters][resident-metrics] report zero peak host KV bytes and zero KV D2H bytes on both ranks. One 8-byte D2H remains per card outside QSA. The resident paged reader preserves E4M3 NaNs in-kernel instead of relying on a host scan of a copied page. In this capture the fused GQA kernel is slower under that mode, but the capture also changes index dispatch; it cannot isolate the NaN-handling cost. Shorter QSA host ranges did not translate into lower HTTP completion time or matched-width TTFT in these runs. Per-card idle time, host API intervals, and summed kernel durations cannot be added to predict a speedup.

The experiment operator reported **141 CPU runtime option tests passed**, **41 CUDA runtime option tests passed** (including the real device-cache path), and **31 SM75 relic-core tests passed, one skipped**. The skip was the out-of-domain, caller-registered upstream persistent top-k check; that op is intentionally absent from this Torch build. These checks qualify the tested paths, not output parity, performance repeatability, or a million-token run.

## Follow-up: device-prefetched PLE and fused PLE compute

The six PLE arms use the same prompts and first-ID timing as the earlier 4K/128 runs. All use integrated FP16, `--kv-cache-dtype fp8` and strict reference-style QSA index dispatch. The independent PLE switches affect eligible 64–4096-row single-request prefill spans:

- `POCKETLLM_QWEN4_PLE_UVA_PREFILL=1` hashes the n-grams on device, prefetches rank-owned FP8 rows from pinned host memory on a side stream, combines raw bytes across the TP pair, and dequantizes. It pins half the table on each rank rather than loading the table into GPU memory.
- `POCKETLLM_QWEN4_PLE_COMPUTE_PREFILL=1` packs the PLE key/value projections and uses fused gating and dilated-convolution kernels that update the residual and convolution state. It does not by itself change the lookup.

`GPU-only` below refers to **KV**, not PLE. The two 2048-cap fixtures replay the **positive prefill widths** observed in the saved vLLM AR and DFlash2 traces. Both run RelicLLM's ordinary autoregressive decode; neither implements the reference scheduler, its extra zero-token steps, nor DFlash2 speculation. The 4096-cap arm uses a single span without the replay fixture.

| PLE follow-up, 4K/128 | Widths (tokens) | KV | Median TTFT (s) | Prefill tok/s | Decode tok/s | First difference vs original | vs saved AR | vs saved DFlash2 |
|---|---|---|---:|---:|---:|---|---|---|
| Fused compute only | 2048 → 64 → 1984 | Mirrored | 2.416041 | 1,695.34 | 3.90 | `— / 5 / 3` | `— / 5 / 1` | `— / — / 1` |
| UVA lookup only | 2048 → 64 → 1984 | Mirrored | 2.399056 | 1,707.34 | 3.92 | `— / 5 / 2` | `— / 5 / 1` | `— / — / 1` |
| Both | 2048 → 64 → 1984 | Mirrored | 1.482612 | 2,762.69 | 5.32 | `2 / 5 / 2` | `2 / 5 / 1` | `2 / — / 1` |
| Both | 2048 → 64 → 1984 | GPU-only | 1.590148 | 2,575.86 | 5.06 | `— / 5 / 2` | `— / 5 / 1` | `— / — / 1` |
| Both | 4096 | GPU-only | 1.144548 | 3,578.71 | 4.03 | `— / 5 / 1` | `— / 5 / 3` | `— / — / 4` |
| Both | 2048 → 256 → 1792 | Mirrored | 1.579218 | 2,593.69 | 5.01 | `— / 5 / 2` | `— / 5 / 1` | `— / — / 1` |

Each gate gives the first differing generated position (1-based) for each prompt; `—` means all 128 IDs agree. The [offline audit][audit] retains the mismatch counts and differing IDs. The fastest AR-width arm keeps the mirror and comes in **190 ms (14.7%) above** saved AR. The DFlash2-width arm is **190 ms (13.7%) above** saved DFlash2. The single span is faster than saved AR on all three prompts, but the widths differ and its median decode rate is only **4.03 tok/s**, versus **6.55** for original RelicLLM and **92.09** for saved AR. The fastest AR-width arm differs from the original on all three outputs; the other PLE arms each differ on two. Each configuration was timed in its own server run; the medians describe the observed configurations, not independent or additive effects of lookup, fused compute or KV residency. The later resident round tests a different cache reader and includes a fresh mirrored control.

### What changed in the AR-width trace

The combined PLE capture keeps the QSA KV mirror. It observes **2048 → 64 → 1984** on both ranks, with the same 4K/1 traced prompt as the earlier captures. Each GPU or host measurement below is per rank, with ranges across the two ranks. The untraced HTTP medians use the separate five-prompt cohort.

| 4K/1 at AR widths | Earlier integrated FP16 | Both PLE paths, mirrored KV | Saved vLLM AR |
|---|---:|---:|---:|
| Median untraced HTTP / traced HTTP (s) | 1.675 / 1.700 | 1.479 / 1.628 | 1.307 / 1.431 |
| Tagged PLE host ranges (ms; different scope coverage) | 161.17–161.53 | 2.19–2.45 | 21.76–23.30 |
| PLE-scoped GPU kernel launches / summed ms | 85 / 10.75–10.90 | 24 / 5.46–5.59 | 27 / 8.03–8.05 |
| Explicit H2D of embedding rows inside PLE scope | 8 MiB | None | None |
| Mapped-host lookup kernel sum (ms) | Not used | 3.01–3.02 | 2.88 |
| QSA KV mirror D2H copies / bytes | 50 / 20 MiB | 50 / 20 MiB | None |

The [PLE trace audit][ple-trace] verifies the same physical card at each TP rank across these captures. The new consumer scope includes the byte collective, dequantization and compute, but **not** the device hash and mapped lookup launched one layer ahead. Three small token-history uploads outside that scope total **32,816 bytes per rank**. The old 8 MiB embedding upload disappeared; the table is still read from mapped host memory. Only 62–81 μs of lookup GPU intervals overlap observed main-stream kernels in this capture, so running on a side stream does not mean the lookup is fully hidden. The saved reference uses a different byte collective and additional PLE annotations. The smaller host scope is not the amount of TTFT saved. QSA still writes the host mirror, while strict index dispatch now scores the first 2,048-token step that the old path bypassed. The trace does not isolate either PLE switch's effect on request latency.

### Untimed checkpoint lookup check

In a separate TP2 [byte check][ple-checkpoint] using the pinned checkpoint, the new UVA lookup matched the original host path **bit for bit at FP16** before PLE gating. It checked the same three benchmark prompts at AR widths plus a 128-token EOS boundary case: **11 spans, 12,416 tokens, 198,656 hash IDs, 25,427,968 raw bytes and 25,427,968 scaled FP16 values per rank**. There were zero mismatches in hash IDs, local bytes, TP-reduced bytes or scaled FP16 values, and ownership partitioned the checked rows (99,332 on rank 0, 99,324 on rank 1). The logical pinned table is **10,240,229,376 bytes per rank**; allocator usage can be higher. This rules out different joined embedding values for these inputs in the lookup check, not differences in later PLE arithmetic or model outputs.

The separate qualification snapshot added input and edge guards without changing the eligible prefill path measured above. On that snapshot the operator reported **32 targeted tests passed**: 20 relic-core tests, including 11 that exercised CUDA, plus 12 mocked runtime-wrapper tests. Neither qualification nor the byte check is a timing run.

## Follow-up: resident KV and two fused prefill operators

The disposable `nanmut.p34HHRuO` snapshot tested an alternative **prefill KV reader**, not a change to autoregressive decoding. Production resident KV preserves E4M3 NaNs. In this snapshot only, leaving `POCKETLLM_QWEN4_KV_FP8_NAN_PRESERVE` unset switched off preservation: the SM75 reader interprets `0x7f` and `0xff` as +480 and −480, like the pinned reader. The captures did not measure whether the selected KV rows contained either code or isolate the effect of that switch. The mirrored control kept its host KV copy and did not exercise the GPU-only NaN branch.

The other two switches select the four-tap GDN causal convolution and the fused QSA head RMSNorm and text RoPE. Both are FP16 SM75 ports for eligible 64–4096-token single-request spans; neither is a fused FP8 cache writer. The earlier target qualification recorded 14 passing core tests (nine on CUDA), three skipped interpreter cases, and 104 passing runtime dispatch tests. Those qualify operator paths, not output-ID parity.

### All eight 4K/128 measurements

The three ID columns show the **first** differing position per prompt (1-based); `—` means all 128 agree. All RelicLLM rows use ordinary AR decoding with both PLE paths enabled. Each row came from a separate server process, with zero prompt cache hits and profiling off.

| KV / added operators | Positive widths | Median TTFT (s) | Input tok/s | Decode tok/s | vs original | vs saved AR | vs saved DFlash2 |
|---|---|---:|---:|---:|---|---|---|
| Mirror control, neither | 2048 → 64 → 1984 | 2.201865 | 1,860.24 | 4.91 | `— / 5 / 3` | `— / 5 / 1` | `— / — / 1` |
| Resident, neither | 2048 → 64 → 1984 | 1.464021 | 2,797.77 | 4.51 | `— / 5 / 2` | `— / 5 / 1` | `— / — / 1` |
| Resident, convolution | 2048 → 64 → 1984 | 1.425409 | 2,873.56 | 4.95 | `— / 5 / 3` | `— / 5 / 1` | `— / — / 1` |
| Resident, norm and RoPE | 2048 → 64 → 1984 | 1.418488 | 2,887.58 | 4.57 | `— / 5 / 2` | `— / 5 / 1` | `— / — / 1` |
| Resident, both | 2048 → 64 → 1984 | **1.412198** | **2,900.44** | 4.90 | `— / 5 / —` | `— / 5 / 1` | `— / — / 1` |
| Resident, both (DFlash2 widths only) | 2048 → 256 → 1792 | 1.419697 | 2,885.12 | 5.22 | `— / 5 / 3` | `— / 5 / 1` | `— / — / 1` |
| Resident, neither | 4096 | 1.136365 | 3,604.48 | 5.12 | `— / 5 / 3` | `— / 5 / 1` | `— / — / 1` |
| Resident, both | 4096 | 1.093456 | 3,745.92 | 5.04 | `— / 5 / 3` | `— / 5 / 1` | `— / — / 1` |

**Schedule correction.** Run `ours-2048.2JzCgim3` used `nanmut.p34HHRuO/dflash-widths`, not the production scheduler. Its scheduler file matches the earlier DFlash2-width fixture (SHA-256 `094f3aa3…`); the AR-width file in `source` is `15571eb9…`. The two fixtures fix different intermediate stops for this 4K prompt. The physical spans of the AR configuration are also confirmed in the two captures below. The long-run client does not itself record worker widths. **No ordinary 2048 → 2048 scheduler was measured in this round.** The DFlash2-width row is 30.4 ms (2.2%) above the saved speculative reference median; it does not implement speculation or demonstrate production performance. The mirror control is slower than the earlier PLE mirrored run (2.201865 vs 1.482612 s); one cohort per process is not enough to assign that difference to the mirror or to host load.

### Comparing the correct captures

These are separate **4K/1** captures with the same traced prompt and AR positive widths. The mirrored fused trace is from the preceding `norm-conv` snapshot; there was no trace of the new 2.201865 s mirrored control. GPU span is first-to-last observed device activity, not TTFT. QSA host time is the per-rank union of QSA-labelled NVTX ranges (including any waits); it is not CPU compute time. Kernel milliseconds are summed on one card. Where two values are shown, they are rank 0 / rank 1, **not** two values to add.

| 4K/1 measure | Earlier mirror, both (`XwOLrNzJ`) | Resident, neither (`fEvqNwr3`) | Resident, both (`dgprkzYM`) | Reference AR (`86oLHVtg`) |
|---|---:|---:|---:|---:|
| Untraced HTTP median / traced HTTP (s) | 1.533668 / 1.645463 | 1.418256 / 1.515899 | 1.350010 / 1.429299 | 1.306634 / 1.431292 |
| GPU span per rank (ms) | 1628.6 / 1628.6 | 1499.6 / 1499.1 | 1416.2 / 1415.9 | 1412.9 / 1415.8 |
| All kernel launches per card | 6,134 | 7,304 | 6,134 | 5,335 |
| QSA host range union (ms) | 1064.0 / 1039.6 | 307.4 / 320.6 | **128.2 / 130.9** | 132.9 / 131.6 |
| QSA kernel sum (ms) | 609.2 / 613.1 | 619.3 / 613.7 | **608.6 / 604.3** | 645.5 / 643.6 |
| D2H **in QSA**, per card: copies / bytes | 50 / 20,971,520 | 0 / 0 | 0 / 0 | 0 / 0 |
| D2H **entire capture**, per card: copies / bytes | 51 / 20,971,528 | 1 / 8 | 1 / 8 | 6 / 36 |

Both resident captures have zero peak host KV allocation and zero reported KV D2H bytes on both ranks. The remaining 8-byte D2H on each rank is **outside** QSA. The fused resident capture records 90 convolution and 30 norm/RoPE launches per card, whereas the resident unfused control records neither symbol. Nearly equal GPU spans in the fused and reference captures coexist with a 43.4 ms difference between their five-sample untraced **HTTP** medians. Neither the short cohort nor the kernel counts replace the **4K/128 streamed first-ID** comparison above.

### Full-ID acceptance

For the fused AR-width run the mismatch **counts**, out of 128 positions per prompt, are **`0 / 84 / 0`** vs original RelicLLM, **`0 / 84 / 126`** vs saved AR, and **`0 / 0 / 122`** vs saved DFlash2. On prompt 2, the first four generated IDs agree with the original; at position 5 the original emits **4**, the candidate **15**. The remaining differences do not compare the same generated history. Prompt 3 matches the original, including first ID **220**; both saved reference runs instead begin with **271**. Token IDs alone give neither a logit margin nor a layer attribution. The references disagree with each other, but the acceptance baseline is unchanged: **none of the eight arms matches the original on all three responses.**

## Target3500: eight AR-width reader experiments

This separate cohort kept TP2, the model and prompt pins, the resident KV cache, both PLE and convolution/RoPE paths, the NaN-preservation-off **benchmark snapshot**, and the same **2048 → 64 → 1984** width fixture. It changed the QSA reader on a **disposable** copy, not production or upstream vLLM. Every median below is a fresh server's three untraced 4K/128 **streamed first-ID** samples after one discarded warmup. There was no speculative decoding. To pass, a reader needed at least 3,500 input tok/s **and** all 384 original greedy IDs.

| Reader / selector | Median TTFT (s) | Input tok/s | Decode tok/s | First differing positions vs original | Mismatches vs original | vs saved AR | vs saved DFlash2 |
|---|---:|---:|---:|---|---|---|---|
| Fresh fused resident control | 1.409655 | 2,905.68 | 4.72 | `— / 5 / 2` | `0 / 84 / 127` | `0 / 84 / 128` | `0 / 0 / 128` |
| Flat identity-page reader | 1.393140 | 2,940.12 | 4.85 | `— / 3 / —` | `0 / 113 / 0` | `0 / 113 / 126` | `0 / 126 / 122` |
| Padded head tile | 1.661721 | 2,464.91 | 4.88 | `— / 5 / —` | `0 / 84 / 0` | `0 / 84 / 126` | `0 / 0 / 122` |
| Predecode live KV | 1.345631 | 3,043.92 | 4.96 | `2 / 5 / 2` | `125 / 84 / 127` | `125 / 84 / 128` | `125 / 0 / 128` |
| Dense, native selector | 0.930036 | **4,404.13** | 5.11 | `— / — / 1` | `0 / 0 / 125` | `0 / 0 / 121` | `0 / 84 / 124` |
| Dense, native selector (fresh repeat) | 0.918731 | **4,458.32** | 5.13 | `— / — / 2` | `0 / 0 / 127` | `0 / 0 / 128` | `0 / 84 / 128` |
| Dense, original tiered selector | 1.424351 | 2,875.70 | 4.47 | `— / 5 / —` | `0 / 84 / 0` | `0 / 84 / 126` | `0 / 0 / 122` |
| Dense, bulk FP32 stable-priority selector | 0.978320 | **4,186.77** | 4.93 | `— / 5 / 1` | `0 / 84 / 125` | `0 / 84 / 126` | `0 / 0 / 120` |

The last three columns are **counts of unequal positions** out of 128 for prompts 1, 2 and 3. The two native-selector dense runs beat the time target on every timed prompt, but disagree with **each other** at all 128 positions of prompt 3, starting at `271` vs `220`. The fresh sparse control also differed from the preceding round's fused resident output on prompt 3 (first difference at position 2). The different processes and changing generated histories do not pin the divergence on a particular operator. Restoring the original tiered selector in the dense arm matched the original on prompts 1 and 3 but missed 84 positions on prompt 2 and missed the speed target. Using bulk FP32 scores with the original stable-priority rule cleared the speed target, but missed 84 and 125 positions on prompts 2 and 3. Stable tie priorities do not establish identical score bits when the GEMM geometry changes. **No arm passed both gates.**

### What was exact, and what changed arithmetic

The flat reader uses a known one-page identity mapping; padded raises the head tile from 8 to 16. The predecode arm converts the live K/V bytes once into the reader's internal scaled FP16 representation for the two wide prefill spans, rather than converting each selected byte repeatedly. It does **not** change the autoregressive decode stage. Against the inherited sparse reader on saved rank-0 inputs from the **first QSA layer only**, each selected sparse configuration produced identical FP16 bits across the three spans: 4,194,304, 131,072 and 4,063,232 elements. These are operator checks, not end-to-end parity or TTFT predictions.

The dense arm keeps the native selector's **unique live IDs and counts**, not a causal-only substitute. It computes QK over the full live width, gathers the selected logits for softmax, scatters **FP16** probabilities into a zero-filled buffer, and computes dense PV. The membership is sparse, but this is a different reduction and rounding order from sparse online softmax. The dense operator replay differed in **540,034 / 4,194,304** FP16 values at 2,048 rows and **404,265 / 4,063,232** at 1,984 rows (maximum absolute difference 0.0009765625 for each). The standalone 64-row dense replay also differed (12,337 / 131,072); the **server did not use dense there**. It retained the flat sparse reader for that span. The original-selector arm also changes who selects the live IDs; it does not establish equality between native and original selections. Source hashes, reader plans and the three raw replay reports are recorded in the [launch manifest][manifest].

**Untimed same-operands check (`ours-2048.Y2O9Gmk9`).** On request 4 (one warmup, then the third measured prompt), both ranks repeated native selection on the same live selector inputs at all ten QSA layers. Each reader consumed its pass's selected indices; the first output continued through the model, the second was discarded. No differences were observed in the 2,048-row span. At 64 rows, **601 / 598** of 640 query rows (rank 0 / 1) differed in index order and FP16 reader output, with identical sorted membership. At 1,984 rows, **19,768 / 19,776** of 19,840 differed in order, **1 / 0** in sorted membership, and **4,740 / 4,366** in output; **4,739 / 4,366** output differences occurred with identical membership. Live counts agreed everywhere. This demonstrates nondeterminism on fixed selector inputs, not that order alone caused each output difference or that any particular change caused a generated token: no second trajectory or logits were collected. The [rank records][same-input] are a diagnostic, not a ninth timing arm.

### Worker capture: the wide spans changed, the middle one did not

The separate [dense dispatch audit][dense-dispatch] for `ours-2048.ZX4Zkekh` records the native MQA score and persistent top-k ten times on **each** span per card. On each of the two wide spans there are ten K/V predecode launches and 160 gather-softmax-scatter launches. The 64-row middle span has ten sparse GQA split-K kernels and ten merges, with no dense softmax-scatter or predecode launches. Decode steps were not profiled.

| Per rank, matched positive widths, 4K/1 | Earlier fused resident sparse (`dgprkzYM`) | Target3500 dense, native selector (`ZX4Zkekh`) |
|---|---:|---:|
| QSA launched kernels per card | 1,280 | 3,040 |
| QSA summed GPU kernel ms (rank 0 / 1) | 608.57 / 604.32 | **102.11 / 101.67** |
| QSA union of host scope ms (rank 0 / 1) | 128.20 / 130.86 | 219.71 / 217.53 |
| Whole GPU span ms (rank 0 / 1) | 1416.25 / 1415.91 | 975.02 / 974.48 |
| Five-prompt untraced HTTP median / one traced HTTP request (s) | 1.350010 / 1.429299 | 0.905862 / 0.989203 |

The dense path submitted **more** launches and occupied the QSA host scope longer, while summed QSA kernel duration was much lower. These are different server captures; their phase sums are not exclusive TTFT savings. Each dense rank still recorded one 8-byte D2H transfer outside QSA, none in QSA. The acceptance times in the eight-arm table come only from the streamed 4K/128 runs, not these short HTTP measurements.

## Order-check: stable selection and six operator controls

A separate nine-run cohort changed the local SM75 reference-dispatch branch of the prefill indexer. The [archived selector][ordered-selector] keeps the existing MQA score kernel, masks invisible groups, then uses stable descending score order for top-k: equal scores retain ascending logical group ID, and within-budget rows use identity order. It does not reinstate the original tiered score computation. The tests used the same fixed AR widths, prompts, FP16 trunk and dense wide/flat narrow reader configuration as target3500 (except where the cache control makes that reader ineligible). This is a disposable reproduction experiment, not a change to the native selector in production. No new worker trace or global scores were collected.

| Configuration | Median first-ID TTFT (s) | Input tok/s | Decode tok/s | First difference vs original | Mismatch counts vs original | vs saved AR | vs saved DFlash2 |
|---|---:|---:|---:|---|---|---|---|
| Stable order A | 0.947524 | **4,322.84** | 4.98 | `— / 5 / —` | `0 / 84 / 0` | `0 / 84 / 126` | `0 / 0 / 122` |
| Stable order B (fresh process) | 0.945142 | **4,333.74** | 5.00 | `— / 5 / —` | `0 / 84 / 0` | `0 / 84 / 126` | `0 / 0 / 122` |
| GDN convolution port off | 1.004563 | 4,077.39 | 4.96 | `— / 5 / 2` | `0 / 84 / 127` | `0 / 84 / 128` | `0 / 0 / 128` |
| PLE fused compute off | 0.959628 | 4,268.32 | 4.76 | `— / 5 / 2` | `0 / 84 / 127` | `0 / 84 / 128` | `0 / 0 / 128` |
| PLE UVA lookup off | 1.169672 | 3,501.84 | 5.14 | `— / 5 / 2` | `0 / 84 / 127` | `0 / 84 / 128` | `0 / 0 / 128` |
| Reference hyper-connection port off | 1.017849 | 4,024.17 | 5.19 | `— / 5 / 3` | `0 / 84 / 126` | `0 / 84 / 128` | `0 / 0 / 128` |
| Reference FP16 router port off | 0.954612 | **4,290.75** | 5.05 | `— / 5 / —` | `0 / 84 / 0` | `0 / 84 / 126` | `0 / 0 / 122` |
| Mirrored BF16 KV instead of resident FP8 | 1.670560 | 2,451.87 | 5.10 | `— / 5 / 2` | `0 / 84 / 127` | `0 / 84 / 128` | `0 / 0 / 128` |
| Routed Marlin off | 2.544983 | 1,609.44 | 5.77 | `— / 5 / 2` | `0 / 84 / 127` | `0 / 84 / 128` | `0 / 0 / 128` |

Three configurations carry the same `0 / 84 / 0` profile: stable order A, its fresh-process repeat B, and the router-off control. For that profile **300 of the 384 original IDs match**. Prompts 1 and 3 match in full; on prompt 2 only 44 of 128 positions match, and the differences are not one contiguous run — they extend from position 5 to 128, so the two trajectories partly reconverge by chance. A and B are separate server processes that returned **the same 384 IDs as each other**, not as the original.

The controls do not agree with each other. Turning off the convolution, the PLE fused compute, the PLE lookup, the reference hyper-connections or Marlin each cost prompt-3 agreement, at position 2 or 3. Turning off the reference router did not: that arm kept prompt 3 and ran at 4,290.75 tok/s. Each switch was flipped once, so these are single observations and do not identify which part of the computation sets the pick. The BF16-KV control also disables GPU-only storage and therefore the dense reader guarded by resident FP8 input; it is not an isolated dtype comparison. None of the controls repaired prompt 2: after the identical four-token prefix the original emitted **4** and each candidate emitted **15**, with 84 mismatches over the full 128 positions.

A tenth configuration was attempted and refused. Running with the packed QSA projection off while the fused norm-and-RoPE operator stayed on made both ranks fail at layer construction with *"Qwen4 QSA RoPE prefill requires the FP16 SM75 packed QSA projection"*; no request was served and there is no benchmark file. The [refusal record][refusal] is kept for the bound it places on this table: the RoPE term cannot be ablated against a packed-projection-off baseline, so its effect was not measured and is not claimed above.

By contrast, both native-selector dense runs in the preceding target3500 cohort matched the original on prompt 2, at the expense of prompt 3. The earlier `full-bf16` arm **did not** repair prompt 2 either (`— / 5 / 3`, counts `0 / 84 / 126`). The narrow **0.125** global-logit margin described below was measured *on the original*, not in order-check. The token change across reader/selection configurations is consistent with sensitivity to accumulation or ordering at a close decision; these data cannot attribute it to a particular operator, dtype or GEMM. Among all archived non-baseline timing arms, none matches the original on both prompts 2 and 3. A separate, untimed crossover diagnostic swapped the decoder and the prompt-derived state at that prefix. Both captures reproduced their archived picks, but the replay's base arm picked `15` where it expected `4`, so the same-source diagonal failed and **the crossover is inconclusive**: no matrix is reported and no cell is read. A six-process stability probe of the same prefix then found the reference arm choosing `15` in five processes and `4` in one, while the candidate chose `15` in all six. See the [fork-state audit][fork-state].

## Repeatability and the numeric gate

Two fresh 4K/128 cohorts used the same seed, prompt order, warmup and every-ID client, with no diagnostic hooks. The reference had prefix caching enabled as before, so every request used a fresh salt; all returned zero cached tokens. On the pinned original RelicLLM, **all three 128-ID sequences repeated bit-for-bit in both cohorts**. On reference AR, prompt 1 repeated across every cohort. For prompts 2 and 3 both reruns diverged from the saved AR outputs at positions 5 and 1, respectively. Comparing the two new AR cohorts to each other, the entire second output agreed, while the third first differed at ID 2. This shows variation in these AR runs, not its cause; it does not relax RelicLLM's original-output gate. The replays' median TTFTs were 4.423 and 3.709 s for original RelicLLM, and 1.308 and 1.311 s for AR. Keep those small cohorts separate rather than ranking candidates by differences of just a few milliseconds.

A separate, deliberately untimed diagnostic captured global top-eight scores after RelicLLM's existing TP gather, or ID-keyed logprobs from vLLM. Without sending the real warmup, the first-eight-ID reproduction counts were 5/6 for original RelicLLM (8-token budget), 4/6 for the earlier combined FP16 arm (128-token budget), and 3/6 for reference AR (8-token budget). Restoring the real warmup before each cohort, the original request order and **128 outputs for every arm** gave 5/6, 5/6 and 2/6 respectively. **Neither diagnostic passed the whole-cohort gate.** In particular, the scores do not establish why prompt 3 diverged in the benchmark. A rank-local logit gap cannot answer this question either.

Prompt 2 has a narrower comparison that is reproducible *inside a single server process*: in both warmed repetitions of both RelicLLM arms, the first eight IDs match each arm's saved run. That is where its reproducibility ends — fresh processes disagree at position 5, as measured below. After the shared generated prefix `220, 16, 15, 15`, both original runs prefer ID 4 over 15 by **0.125** logit units. The earlier combined FP16 arm reverses those same two IDs, preferring 15 by **0.9921875** and **0.4296875**, respectively. These are differences *within* the global logits at the same prefix in each run, not comparisons of raw logits to normalized logprobs. This is a real change in ordering, not a tie in either arm; it does not identify the responsible layer. No post-divergence scores are compared.

**The reference arm does not hold this position, measured on the archived served path.** Two fresh original server processes were started with the archived original launch — `ours-4096` chunk 4096, BF16 activations, no `--kv-cache-dtype fp8`, `--max-model-len 1048576`, `--no-enable-prefix-caching` — and driven by the archived every-ID client at seed 327166, one warmup and three measured 4K/128 requests per cohort, two cohorts per process. Every request returned zero cached tokens. Against the archived original cohort:

| Fresh process | Cohort | Differing positions, prompts 1/2/3 | First difference |
|---|---|---|---|
| 1 | 1 | `0 / 84 / 0` | prompt 2, ID 5 (`4` → `15`) |
| 1 | 2 | `0 / 0 / 0` | — |
| 2 | 1 | `0 / 0 / 127` | prompt 3, ID 1 (`220` → `271`) |
| 2 | 2 | `0 / 84 / 0` | prompt 2, ID 5 (`4` → `15`) |

Cohort median TTFTs were 4.491/3.707 and 3.696/3.723 s, in the archived order of magnitude; they are recorded for that only and are not a benchmark. **The pinned original RelicLLM therefore does not reproduce its own archived IDs**: at prompt 2 position 5 it emitted `4` in two of four fresh cohorts and `15` in the other two, and at prompt 3 position 1 it changed the whole 128-ID trajectory in one. Prompt 1 reproduced in all four.

The archived repeatability control did not see this because it compared two cohorts **inside one server process** against the archived cohort from a second process; its zero-difference result is what two cohorts of one process look like, not a statement about fresh processes. The earlier [fork-state probe][fork-state] reached the same position independently — six fresh processes, `15` in five and `4` in one — through a direct driver that bypasses the scheduler, so it is consistent with this table without being the evidence for it.

**Consequence for the gate, stated without relaxing it.** A test that demands all 384 IDs of the single archived original cohort cannot be passed at these positions by any implementation, including a rerun of the original itself. This report records the measured flip counts rather than treating the reference as a fixed string. It does **not** restate the gate: every timing arm above remains **not passed**, no candidate is promoted, and neither diagnostic contributes a row to any table. Restating the gate — for instance scoring only positions where the reference's own fresh processes agree, and reporting per-position flip counts elsewhere — is a separate decision that has not been taken here.

## Acceptance against the original's own outcomes

An earlier version of this section argued that, against every outcome the original actually
produced, the 4,300 tok/s arm emits nothing new. That claim is **withdrawn**. It was true of
the two archived candidate runs and false as a statement about the configuration.

The record still shows the two archived runs matching an outcome the original itself
produced:

| Prompt | Distinct 128-ID outcomes the original emitted | Which original runs gave each | Archived arm (A and B) |
|---|---|---|---|
| 1 | 1 | all five | **identical** to that outcome |
| 2 | 2 | archived outcome in 3 of 5; the other in 2 of 5 | **identical** to the second outcome |
| 3 | 2 | archived outcome in 4 of 5; the other in 1 of 5 | **identical** to the archived outcome |

But fresh runs of the same staged configuration do not stay inside that set:

| Fresh run | 4,096-token input tok/s | Prompt 1 | Prompt 2 | Prompt 3 |
|---|---:|---|---|---|
| control (own launch script) | 4,126.17 | in set | in set | **outside** (127 positions from the archived outcome) |
| bench2 | 4,253.98 | in set | in set | **outside** |
| bench4 | 4,315.99 | **outside** (2 positions from the archived outcome) | in set | in set |
| bench3 | 4,352.95 | in set | **outside** | **outside** |

So on prompt 3 the configuration produced at least three distinct 128-ID sequences across
seven runs, and on prompt 1 at least three. The archived pair agreeing with each other on
**all 384 positions** describes those two runs; a control of the same staged snapshot did
not reproduce them. The same is true of the speed: the archived 4,322.84 / 4,333.74 sit
inside a fresh spread of roughly 4,126–4,353 tok/s, and the control measured 4,126.17.

What the outcome set still supports is narrower: the original's own runs split on prompts 2
and 3, so a candidate that takes the other branch is not automatically wrong. It does not
support calling the arm's output "nothing new", and it does not identify a layer, an
operator or a reduction order.

## Real prose: a crash found and cleared

Random token IDs cannot show whether a configuration still answers a question, and they
never exercise a prompt length other than 4,096. Three prompts built from a 1.53M-character
Chinese novel — *continue*, *summarize*, *answer a question about the protagonist* —
tokenize to **4,096 / 4,093 / 4,095** tokens, so two of them end one and three tokens short
of the resident-prefill length.

The baseline (original, BF16, one 4,096-token span) produced coherent Chinese on all three
in 22.50 / 21.61 / 26.62 s.

The dense-reader configuration **crashed** on the 4,093-token prompt: HTTP 503, no tokens,
both TP ranks exiting with an `AssertionError` at `qsa_dense_reader_sm75.py:75` — *"the
dense QSA reader is built for the measured Qwen4 TP2 prefill shapes only"*. The staged
reader accepts only row counts **64, 1984 and 2048**, the widths the 4,096-token study
happened to produce; a prompt one token short ends in a span of **1983 or 1981**, which the
plan does not name. The 4,096-token prompt itself completed on that build in 107.6 s. That
figure is a report from the run session — no client payload for it survived the crash — so
it is recorded as a report, not as a payload.

A fallback (a span the plan does not name keeps the pinned sparse reader instead of raising)
cleared it: all three prompts then generated coherent Chinese in 35.35 / 34.04 / 34.13 s,
and the 4,096-token random-ID case measured **4,315.99** tok/s.

This is the acceptance basis for **ordinary generation**, and the crash is recorded as a
defect the test found, not as a passed gate. The 384-ID gate stays unpassed and unrelaxed,
no candidate is promoted, and no row is added to any timing table. The records,
the crash log and the three tools are in the [prose verification][prose].

## Six fresh processes at 4,096: speed is stable, generated tokens are not

Every 4,300-class figure so far rested on two processes. Two runs cannot establish a spread,
and this box's measurement floor for one fixed configuration is 10.5%. So the configuration
was rerun in **six separate server processes**, each waiting for GPU 2 to return to 40 C, each
carrying one warmup and three timed requests, all eighteen requests at zero cached tokens.

| Run | tok/s | Median TTFT | Start → end |
|---|---|---|---|
| 1 | 4,173.51 | 0.981427 s | 38 → 56 C |
| 2 | 4,270.67 | 0.959099 s | 40 → 57 C |
| 3 | 4,392.35 | 0.932531 s | 40 → 60 C |
| 4 | 4,266.68 | 0.959997 s | 40 → 69 C |
| 5 | 4,430.00 | 0.924606 s | 40 → 67 C |
| 6 | 4,338.39 | 0.944130 s | 40 → 67 C |

Median **4,304.53**, mean 4,311.93, min 4,173.51, max 4,430.00, **spread 5.96%**, standard
deviation 93.8. The spread sits inside the 10.5% floor, so throughput is stable at this length
and the archived 4,322.84 / 4,333.74 sit at its median.

Generated IDs are a different matter. Across the six processes, prompt 1 produced **2** distinct
128-ID sequences, prompt 2 produced **2**, and prompt 3 produced **6 — a different sequence every
time**. The original produced 1, 2 and 2 over five runs. So the configuration is not merely
sensitive at prompt 3; it has no reproducible output there at all.

Two mechanisms in this configuration accumulate in a schedule-dependent order. Marlin reduces a
shared output slice with `atomicAdd` (`marlin_template.h:1491`) when several SMs contribute, and
the native selector claims its output slots with `atomicAdd` on a shared counter
(`persistent_short_topk.cuh:191`). The opt-in stable branch fixes the second one for this
configuration; the first is upstream in the packed Marlin expert bank. **Neither has been
isolated by an experiment**, so no cause is claimed for any particular flipped token. The
records are in the [length sweep bundle][sweep].

## Other input lengths: 4,300 is one length, not the configuration

The reader plan and the span fixture are both written for 4,096 tokens, and
`_forward_paged_prefill` returns `None` once `past_len + rows` exceeds 4096 — so anything longer
never reaches the dense reader at all. Measured, one fresh process per length, three timed
requests each, zero cached tokens:

| Input tokens | Median TTFT | tok/s | Three-request spread |
|---|---|---|---|
| 1,024 | 0.229388 s | 4,464.04 | 0.73% |
| 2,048 | 0.359322 s | **5,699.62** | 0.23% |
| 3,072 | 0.910416 s | 3,374.28 | 2.54% |
| 4,096 | 0.904574 s | 4,528.10 | 5.73% |
| 6,144 | 2.313345 s | 2,655.89 | 0.25% |
| 8,192 | 3.826587 s | 2,140.81 | 1.61% |

Three things follow. **2,048 is faster than 4,096** — it is one span at a row count the reader
was measured on, where 4,096 needs three. **3,072 is slower than 4,096** — it splits into
2048 / 64 / 960, and 960 is not a row count the plan names, so the last span falls back to the
sparse reader. **6,144 and 8,192 fall to 2,655.89 and 2,140.81** because they never reach the
opt-in path. The real range of this configuration is therefore 2,140.81 to 5,699.62 tok/s
depending on length, not a single 4,300 number.

These sweep figures use a different client path from the six-process rerun above, so their
4,096 values are not directly comparable; each is reported as its own run.

The 1,024-token length **crashed on its first attempt**: `RuntimeError: The size of tensor a
(512) must match the size of tensor b (256)` at `qsa_indexer_prefill.py:213`, because the stable
branch sorted a 256-column row and sliced it to a 512-wide block budget. The defect only appears
below 2,048 tokens, which is why no earlier measurement saw it. The fix is relic-core PR #52 and
the 4,464.04 tok/s above is from after it.

## Rechecking the evidence
## Rechecking the evidence

The [evidence bundle][evidence] contains 57 raw 4K/128 files and 14 compact 4K/1 trace projections. The nine order-check runs are separate from the eight target3500 runs, their dense worker capture and the untimed same-operands control. The refused packed-projection configuration is kept as a record, not a row. The [full output-ID audit][audit], repeatability and score controls, [scoped kernel audit][linears], [PLE trace audit][ple-trace], [lookup byte check][ple-checkpoint] and [checkpoint audit][checkpoint] can be checked against the [launch manifest][manifest]. No Nsight database is checked in. The [bundle README][evidence] gives the exact flags and analysis commands. The separate [reference provenance](<../architecture/qwen4_35b_a3b_target_provenance.md>) explains why the community throughput target is not one of these measurements. The [fork-state audit][fork-state] keeps its own six per-rank records, stability summary, tool versions and digest list, and contributes no row here.

[evidence]: <https://github.com/lvyufeng/RelicLLM/tree/master/tests/data/qwen4_exp/tp2-sm75-prefill-1to1>
[manifest]: <https://github.com/lvyufeng/RelicLLM/blob/master/tests/data/qwen4_exp/tp2-sm75-prefill-1to1/manifest.json>
[audit]: <https://github.com/lvyufeng/RelicLLM/blob/master/tests/data/qwen4_exp/tp2-sm75-prefill-1to1/id-audit.json>
[linears]: <https://github.com/lvyufeng/RelicLLM/blob/master/tests/data/qwen4_exp/tp2-sm75-prefill-1to1/linear-kernel-audit.json>
[checkpoint]: <https://github.com/lvyufeng/RelicLLM/blob/master/tests/data/qwen4_exp/tp2-sm75-prefill-1to1/checkpoint-audit-7d83fac3.json>
[ordered-selector]: <https://github.com/lvyufeng/RelicLLM/blob/master/tests/data/qwen4_exp/tp2-sm75-prefill-1to1/sources/order-check/qsa_indexer_prefill.py#L195-L225>
[same-input]: <https://github.com/lvyufeng/RelicLLM/tree/master/tests/data/qwen4_exp/tp2-sm75-prefill-1to1/controls/target3500-same-input>
[refusal]: <https://github.com/lvyufeng/RelicLLM/blob/master/tests/data/qwen4_exp/tp2-sm75-prefill-1to1/controls/order-check-packed-proj-refusal.txt>
[fork-state]: <https://github.com/lvyufeng/RelicLLM/tree/master/tests/data/qwen4_exp/tp2-sm75-fork-state>
[prose]: <https://github.com/lvyufeng/RelicLLM/tree/master/tests/data/qwen4_exp/tp2-sm75-prose-verify>
[sweep]: <https://github.com/lvyufeng/RelicLLM/tree/master/tests/data/qwen4_exp/tp2-sm75-length-sweep>
[dense-dispatch]: <https://github.com/lvyufeng/RelicLLM/blob/master/tests/data/qwen4_exp/tp2-sm75-prefill-1to1/target3500-dense-dispatch.json>
[dispatch]: <https://github.com/lvyufeng/RelicLLM/blob/master/tests/data/qwen4_exp/tp2-sm75-prefill-1to1/qsa-dispatch-audit.json>
[resident-metrics]: <https://github.com/lvyufeng/RelicLLM/blob/master/tests/data/qwen4_exp/tp2-sm75-prefill-1to1/traces/ours-resident-ar-metrics.txt>
[ple-checkpoint]: <https://github.com/lvyufeng/RelicLLM/blob/master/tests/data/qwen4_exp/tp2-sm75-prefill-1to1/controls/ple-checkpoint-bytes.json>
[ple-trace]: <https://github.com/lvyufeng/RelicLLM/blob/master/tests/data/qwen4_exp/tp2-sm75-prefill-1to1/ple-trace-audit.json>
