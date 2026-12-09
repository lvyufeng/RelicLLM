# Qwen4 NVFP4 TP2 prefill evidence on SM75

This directory accompanies the [paired prefill report](<../../../../docs/performance/qwen4_tp2_prefill_1to1.md>). It contains synthetic-prompt benchmarks and compact projections of completed traces, not checkpoints, host logs or Nsight SQLite databases.

| Artifact | What it records |
|---|---|
| [Launch manifest](<manifest.json>) | Same physical pair, pinned checkpoints and reference image, variant settings, per-run IDs, workload controls and SHA-256 checksums for the retained payloads. A snapshot label is not a clean Git revision. |
| [4K/128 benchmark rows](<benches/>) | 57 unchanged long-run client outputs, including the eight target3500 runs and the separate nine-run order-check cohort. Each has three timed prompts and 128 IDs per prompt. |
| [Staged order-check selector](<sources/order-check/qsa_indexer_prefill.py#L195-L225>) | Exact source bytes of the stable-order branch used for order-check. This is an evidence payload, not the production selector. The manifest identifies the source, runners, and the six enabled-operator controls plus a joint cache control. The [refused packed-projection configuration](<controls/order-check-packed-proj-refusal.txt>) is recorded separately; it produced no timing. |
| [Fork-state crossover](<../tp2-sm75-fork-state/README.md>) | A separate, untimed diagnostic that swaps decoder and prompt-derived state at the shared prefix of prompt 2. Both captures reproduced their archived picks; the replay did not reproduce its own arm, so the crossover is inconclusive and no matrix exists. A served-path control then ran two **fresh original server processes**, two cohorts each: prompt 1 reproduced in all four cohorts, prompt 2 in two and prompt 3 in three, so the pinned original does not reproduce its own archived IDs across processes. The gate is not relaxed here; every arm stays not passed. |
| [Real-prose verification](<../tp2-sm75-prose-verify/README.md>) | Three 4,096-token prompts built from a Chinese novel, sent to both configurations: coherent output, a crash on the 4,093-token prompt in the dense reader’s hard-coded row set, and the fallback that cleared it. Also re-measures the 4,096-token case at 4,315.99 tok/s beside a control of the same snapshot at 4,126.17, and records that the archived 4,322.84 no longer reproduces. Untimed; adds no table row. |
| [4K/1 trace projections](<traces/>) | 14 exports, including [resident unfused](<traces/ours-resident-nanoff-ar.json>), [resident fused](<traces/ours-resident-both-ar.json>) and [target3500 dense](<traces/ours-target3500-dense-ar.json>). Each includes five untraced HTTP samples and one separate traced request. |
| [Input and output-ID audit](<id-audit.json>) | Input SHAs, timing statistics, output sequence hashes, first differences, and counts of unequal positions for all 1,596 pairs of long-run arms. |
| [Scoped linear-kernel audit](<linear-kernel-audit.json>) | Per-card Marlin and GEMM/GEMV-named launch counts and summed durations in eleven traces, with the SQL query used to distinguish routed MoE from other scopes. |
| [Target3500 worker dispatch](<target3500-dense-dispatch.json>) and operator replays ([flat tuning](<controls/target3500-flat-replay.json>), [sparse](<controls/target3500-sparse-replay.json>), [dense](<controls/target3500-dense-replay.json>)) | Dense trial kernel counts by worker span, plus a separate one-layer, one-rank FP16 replay check and CUDA-event times. Replay timing is not TTFT. |
| [Untimed target3500 same-operands control](<controls/target3500-same-input/>) | Thirty layer records per rank on the fourth request. Two passes use the same live native-selector operands; counts of differing index order, sorted membership, reader FP16 rows and live counts are defined in the manifest. The second output is discarded; no forked logits, acceptance IDs or TTFT sample. |
| [GDN convolution and QSA norm/RoPE dispatch](<norm-conv-kernel-audit.json>) | Named kernel counts and durations per card and NVTX launch scope. The [scheduler audit](<reference-scheduler-audit.json>) separately records why AR and DFlash2 have different positive widths. |
| [QSA dispatch audit](<qsa-dispatch-audit.json>), [resident counters](<traces/ours-resident-ar-metrics.txt>), and [combined PLE counters](<traces/ours-ple-ar-metrics.txt>) | Score and persistent top-k launches per annotated worker step and saved counters for host-KV allocation and transfers, with and without the mirror. |
| [PLE trace audit](<ple-trace-audit.json>) | Same-rank comparison of host scopes, named kernels, streams, and explicit copies in the integrated, combined PLE, and reference AR captures. Host scopes cover different work; the audit does not estimate latency saved. |
| [Untimed TP2 PLE checkpoint byte check](<controls/ple-checkpoint-bytes.json>) | Original-host vs mapped lookup hash IDs, local and reduced bytes, and scaled FP16 bits on 11 spans per rank; no logits or timing. The [separate CUDA probe](<../../../probe_qwen4_ple_tp2.py>) generated this artifact. |
| [Pinned checkpoint audit](<checkpoint-audit-7d83fac3.json>) | Header/index reconciliation, scope and dtype counts, hashes, FP32 routed-expert scale checks, KV scale absence, and a limited FP8 group-scale sample. |
| [Full-length repeat controls](<controls/repeats-audit.json>) | Two extra uninstrumented cohorts on each of original RelicLLM and reference AR, with 128 emitted IDs per prompt. The four raw client outputs are under `controls/`, separate from the timing-arm table. |
| [Untimed global-score diagnostics](<controls/global-precision.json>) and [warmed full-length repetitions](<controls/warmed-global-precision.json>) | First eight global score records per sample (or vLLM ID-keyed logprobs), with per-repeat checks against the saved run. The warmed data additionally retain all 128 emitted IDs. A failed reproduction gate is not permission to compare different output histories. |

## Check the saved data without a server

From this directory, use Python 3.10 or newer with only the standard library:

```sh
python3 -B audit_benches.py | diff -u id-audit.json -
python3 -B audit_repeat_controls.py | diff -u controls/repeats-audit.json -
python3 -B summarize_nsys.py --self-test
```

The prompt generator uses `random.Random(seed)`, one `randrange(1000, 200000)` for each of 4,096 IDs, and the same stream for warmups and timed samples. The checksum is SHA-256 of the UTF-8 bytes of `json.dumps(prompt_ids)` with Python's default separators. The 4K/128, untraced 4K/1 and traced 4K/1 cohorts use separate seeds. Only 4K/128 records output IDs; an empty `output_ids` array in the short-cohort data does not denote a missing generated token.

Per-card trace timing is in integer nanoseconds. `wall_span_ns` spans first to last observed GPU work; `union_active_ns` counts overlapping kernel/copy/memset intervals once; `idle_gap_ns` is the difference. Each phase's `sum_ns` is a sum of GPU record durations, not a union or a request-latency component. Under `detail`, the positive-step and prefill-model CPU fields union only nonzero-token worker/model intervals. Each `worker_steps` entry lists the observed token rows and the GPU work attributed through CUDA launch APIs enclosed in that step, even when the kernels actually execute afterward. Work whose API has no enclosing step remains outside those per-step totals. `phase_cpu` unions host NVTX intervals separately within each phase and is not hardware CPU time; it is not additive across scopes or ranks.

`detail.qsa_cuda_cpu_api_union_ns` is the union of host API intervals covered by the QSA scopes. In `qsa_gpu_memcpy_by_cupti_kind`, 1 is H2D, 2 is D2H and 8 is D2D in these exports. The D2H sync breakdown measures the immediately following same-thread `cudaStreamSynchronize` API, not a separate GPU transfer. Paired collective overlaps represent shared intervals on the trace clock, not measured wire time.

To reproduce the checkpoint inspection using a local copy of the pinned model, run the read-only [checkpoint auditor](<audit_qwen4_nvfp4_checkpoint.py>). It checks the metadata hashes, reconciles index entries to shard headers, reads each FP32 expert weight global and optionally samples 60 group-scale tensors. It does not load the complete checkpoint or require CUDA. The retained report used public byte-range reads of the same revision; its `source` field records that provenance and is not expected in the local output.

```sh
python3 -B audit_qwen4_nvfp4_checkpoint.py "$CHECKPOINT_DIR" --expect-pinned --sample-group-scales
```

The resident-round historical run label for `ours-2048.2JzCgim3` was misleading. Its [unchanged client rows](<benches/4k128-resident-both-dflash-widths.json>) belong to `nanmut.p34HHRuO/dflash-widths`: a disposable 2048 → 256 → 1792 positive-width replay, not a production scheduler and not speculative execution. `ours-resident-nanoff-ar` and `ours-resident-both-ar` are separate 4K/1 captures; use each capture's own projection and metrics. Both used the experimental NaN-handling behavior of the archived snapshot with its switch unset. **Production resident KV preserves NaNs; neither this switch nor the benchmark default should be inferred from the installed runtime.** For the exact frozen inputs use the fixture and overlay hashes in the manifest, not a new experiment.

Checksum coverage includes every regular payload beneath this directory except the manifest itself and generated Python bytecode (`__pycache__`, `*.pyc`, `*.pyo`). The [offline evidence tests](<../../../test_qwen4_tp2_prefill_evidence.py>) check coverage, reproduce the saved audits, and check the resident run IDs, source fixtures, metrics attribution and first-difference counts.

## Repeat with your own isolated servers and files

The [client](<prefill_request.py>) sends requests only to localhost; it does not start or stop servers or change cache settings. Substitute your port for `PORT` and use the argv and environment from the [launch manifest](<manifest.json>). The integrated, cache, and PLE arms pass `--dtype half --kv-cache-dtype fp8` and leave the legacy override under `environment_unset` unset. Apply the arm's `POCKETLLM_QWEN4_KV_GPU_ONLY` and `POCKETLLM_QWEN4_QSA_REFERENCE_DISPATCH` settings; the latter is distinct from the client's `--reference`, which selects vLLM streaming fields. For PLE, also apply `POCKETLLM_QWEN4_PLE_UVA_PREFILL` (lookup) and `POCKETLLM_QWEN4_PLE_COMPUTE_PREFILL` (compute). The manifest identifies each frozen source and the fixed-width fixture, if used. Replaying the observed DFlash2 widths does not enable speculation. The RelicLLM 4K/128 arm requires the benchmark-only token-ID/usage and ignore-EOS adapter; a production text-only SSE response cannot reproduce the output-ID audit.

```sh
python3 -B prefill_request.py --port "$PORT" --seed 327166 --warmup 1 --runs 3 \
  --max-tokens 128 --out bench-4k128.json
python3 -B prefill_request.py --port "$PORT" --seed 4242 --warmup 2 --runs 5 \
  --max-tokens 1 --out bench.json
```

For the uninstrumented repeat controls, run the 4K/128 command twice against the **same** serving process for each arm, saving each cohort separately. Each invocation sends one real warmup. For the reference control, add `--reference --fresh-reference-cache-salt` so every streaming request, including the warmup, uses a new cache salt. The diagnostic score captures are separate from these repeats and are not TTFT measurements.

For the traced request, warm the worker before starting capture, enable only CUDA/NVTX with the manifest's switches, and run the seed-83721, zero-warmup, one-sample 4K/1 request. Stop capture while both ranks are still alive. Depending on the Nsight installation, a QDSTRM produced in a container may first need import and SQLite export using the matching Nsight host installation. The [summarizer](<summarize_nsys.py>) opens a completed export read-only; [the projector](<project_trace.py>) additionally expects `bench.json` and single-row `traced.json` next to that SQLite file. Both print JSON to stdout when invoked as below:

```sh
python3 -B summarize_nsys.py trace.sqlite --json - > summary.json
python3 -B project_trace.py trace.sqlite --run-id "$RUN_ID" > trace-projection.json
```

The raw captures remain with the experiment operator and can be identified by their run IDs. The retained projections and raw client rows are enough to reproduce the published timing and output-ID tables without re-running a model. Run the saved queries in the linear-kernel and dispatch audits against the corresponding completed SQLite exports to check their per-scope counts.

The [PLE comparison script](<compare_ple.py>) uses Python 3.11 or newer, with no GPU or model dependencies. Give it the parent of `ours-integrated-ar`, `ours-ple-ar`, and `ref-ar`, each containing `trace.sqlite` and `traced.json`:

```sh
python3 -B compare_ple.py "$TRACE_DATA_DIR" | diff -u ple-trace-audit.json -
```

The separate [checkpoint byte probe](<../../../probe_qwen4_ple_tp2.py>) is not an offline trace check. From the repository root on an isolated SM75 pair, use the pinned checkpoint and the qualification snapshot identified in the manifest. `OUT_DIR` is a separate output directory, not this bundle:

```sh
torchrun --standalone --nproc-per-node=2 tests/probe_qwen4_ple_tp2.py \
  --model "$CHECKPOINT_DIR" --output "${OUT_DIR:?}/ple-checkpoint-bytes.json"
```
