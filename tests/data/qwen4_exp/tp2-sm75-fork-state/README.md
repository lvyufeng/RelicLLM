# Qwen4 TP2 fork-state crossover: plan, tool and gate

At one fixed generated prefix this diagnostic swaps the two things that could explain a
changed greedy pick — the **decoder** and the **prompt-derived state** — so the
observation is a 2×2 crossover instead of two trajectories compared after they diverge.

**The run is complete and the crossover is inconclusive.** The captures reproduced both
arms' archived picks; the replay did not reproduce its own arm, so the protocol admits no
matrix and none is reported. A separate stability probe then showed the reference arm
itself flipping this pick across processes. What that changes for the acceptance gate is
stated below, and it is a restatement question rather than something this page decides.

This is **not** a timing measurement. The harness starts no HTTP server and records no
first-token latency, so throughput must never be derived from this directory.

## The decision under study

Sample 2 of the audited 4K cohort. Both arms generate the same first four IDs —
`220, 16, 15, 15` — and disagree at the fifth: original RelicLLM emits `4`, the
stable-order arm emits `15`. The original's margin over `15` at that prefix is **0.125**
logit units, measured on the original only.

Two cut points follow from that prefix:

| Cut | Cache length | What is swapped there |
|---|---:|---|
| 0 decode inputs consumed | 4,096 | the whole prompt-derived state, at a fixed decoder |
| 3 decode inputs consumed | 4,099 | only the final one-token decode, at the same incoming state |

Rows are the state's origin and columns are the decoder running on it. The diagonal is
each arm with its own state; the off-diagonal cells are the two interventions.

## What was observed

The probe ran with `Q4_CACHE_CAPACITY=1048576`, the archived server's lane limit rather
than the request length. That matters: at the tool's default 4224 the base native control
failed to reproduce its archived pick, because capacity changes the optional device
shadow and the pooled index page geometry. The 4224 attempt produced no archived record.

| Record | Arm | Pick at the fork | Expected | Note |
|---|---|---|---|---|
| `s2.capture.base.rank{0,1}.json` | base | `4` | `4` | reproduced; both TP ranks agree |
| `s2.capture.order-check-a.rank{0,1}.json` | order-check-a | `15` | `15` | reproduced; both TP ranks agree |
| `s2.replay.base.rank{0,1}.json` | base | `15` | `4` | **did not reproduce**; no rows written |

The two captures also record the fork margins, id4 minus id15: **+0.125** on base and
**-0.125** on order-check-a. Those are the values of one run each, not constants.

**The replay failed its own arm**, so the same-source diagonal never held, the cut was
uninterpretable and no 2×2 matrix exists. The failure was written out rather than
discarded, and no off-diagonal cell is read from it.

A separate stability probe ran six fresh processes per arm — same prompt, capacity
pinned, no state written, nothing exchanged between processes:

| Arm | Picks at the fork | id4 minus id15 margins |
|---|---|---|
| base | `15` ×5, `4` ×1 | -0.375 ×5, +0.125 ×1 |
| order-check-a | `15` ×6 | -0.0938, -0.3516, -0.4922, -1.2812, -1.3125, -2.1094 |

So the original arm's pick at the fork is not stable across processes here: `15` in five and
`4` in one. The margins move with the run as well, so `0.125` describes the archived run and
nothing more.

**The served path says the same, so this is not an artefact of the probe.** The probe
calls `forward_iteration` directly and feeds a single `[4096]` span where the archived run
went through the scheduler's `2048 → 64 → 1984` split, so on its own it could only describe
its own configuration. A separate control closed that gap: two **fresh original server
processes**, started with the archived original launch (`ours-4096`, chunk 4096, BF16
activations, no `--kv-cache-dtype fp8`, `--max-model-len 1048576`,
`--no-enable-prefix-caching`), two cohorts each, driven by the archived every-ID client at
seed 327166. All twelve requests returned zero cached tokens.

| Fresh process | Cohort | Differing positions, prompts 1/2/3 | First difference |
|---|---|---|---|
| 1 | 1 | `0 / 84 / 0` | prompt 2, ID 5 (`4` → `15`) |
| 1 | 2 | `0 / 0 / 0` | — |
| 2 | 1 | `0 / 0 / 127` | prompt 3, ID 1 (`220` → `271`) |
| 2 | 2 | `0 / 84 / 0` | prompt 2, ID 5 (`4` → `15`) |

Prompt 1 reproduced in every cohort; prompt 2 in two of four; prompt 3 in three of four.
So **the pinned original does not reproduce its own archived IDs across fresh processes**.
The cohort medians (4.491 / 3.707 and 3.696 / 3.723 s) sit in the archived order of
magnitude and are recorded for that only; they are not a benchmark.

The archived repeatability control did not see this because its two repeat files are two
cohorts **inside one server process** — `cohorts_per_server_process=2` in the launch
manifest. Its zero-difference result is what one process looks like, not a statement about
fresh processes. No layer, operator, dtype or reduction order is identified, and nothing is
said about positions outside these two forks.

### What this means for the acceptance gate

The gate is **not** changed here, but what it can mean has changed. A test that demands
**all 384** IDs of the single archived original cohort cannot be passed at these positions
by any implementation, including a rerun of the original itself, so requiring it would be
requiring a reproduction the reference cannot produce. This page therefore records the
measured fresh-process counts instead of treating that cohort as a fixed string.

It does **not** restate the gate and does **not** relax it. Every timing arm in the sibling
cohort remains recorded as **not passed**, no candidate is promoted on the strength of this
diagnostic, and no row is added to any table. Restating the gate — for example scoring only
at positions where the reference's own fresh processes agree and reporting per-position
flip rates elsewhere — is a separate decision that has not been taken, and nothing on this
page takes it.

## Readback protocol

1. **capture** — prefill 4,096 tokens at the fixed AR widths, then feed the four common
   IDs one at a time. At each cut: read the live cache, keep a native copy for the
   projection controls, canonicalize, and store the projected state with its canonical
   hash and per-tensor change counts. Every prefix position must reproduce the archived
   sequence for that arm; a capture that no longer reproduces its own benchmark never
   becomes an origin.
2. **canonicalize** — project to what both precisions can hold: FP8 KV codes,
   BF16∩FP16 convolution, index and PLE values, exact FP32 recurrence. The base arm runs
   BF16 and this arm FP16, so a restored cache is a **projection** of the source arm's
   state, not a copy. Refuse overflows and NaNs rather than clamping an E4M3 NaN to ±480.
3. **replay** — for each (cut, state origin, decoder) cell build a fresh cache, restore,
   demand the canonical hash and a lossless re-read, then step the remaining common IDs
   and stop at the first disagreement. Predictions after an early fork are never compared.
4. **summarize** — one 2×2 grid per cut, with the four control flags and both diagonals.

## Gate

A cut is interpretable only when all of these hold:

- every cell reproduces the shared prefix before the fork, and both TP ranks report the
  same picks for that cell;
- the incoming state signature is identical across the two decoders, so a cell differs
  only in what was swapped;
- `restore()` re-reads the destination and demands the canonical hash plus a lossless
  re-projection before the first step is taken;
- **both diagonals** reproduce the pick each arm made natively at that cut.

The last one is the gate that matters. A diagonal that moves means the projection, not
the intervention, changed the decision, and the whole cut is uninterpretable. Only after
both diagonals hold may an off-diagonal cell be read as the effect of swapping state or
decoder — and only for this prompt, this sample and these cut points. A contrast that
does not move the pick does not establish invariance on native state or on another
prompt, and no cell attributes a mechanism to a kernel, a dtype or a reduction order.

**The gate is per diagonal and per pre-fork history, never TTFT.**

It was applied and it failed: the replay's base arm did not reproduce its own pick, so the
cut is recorded as uninterpretable and nothing is read from it. A failed control is a
result; it is archived rather than deleted.

## Reproducing the plan

The plan is derived, not hand-written. With a checkout of the runtime and the sibling
timing bundle:

```bash
python -B tool/locus.py plan \
  --bundle ../tp2-sm75-prefill-1to1 --a base --b order-check-a --sample 2
```

That reads the two archived 4K/128 payloads, takes the first differing ID of sample 2 and
emits both cuts. It reproduced [`plan.json`](plan.json) byte for byte when this audit was
written, and [`audit.json`](audit.json) records the digest.

## Running the diagnostic

[`harness/fork.sh`](harness/fork.sh) is the driver. It takes every path as an
environment input — `PY`, `CKPT`, `BASE`, `SOURCE_BASE`, `CORE_BASE`, `SOURCE_ORDER`,
`CORE_ORDER`, `EXT_DIR` and a writable `SNAPSHOT_ROOT` — so the file itself records no
host layout. The two staged trees
must match the release records in the sibling bundle; the capture refuses to run when a
`POCKETLLM_*` value disagrees with the launch manifest, so a stale staging directory
cannot masquerade as an arm. The harness holds the same exclusion lock as the benchmark
runner and requires both physical cards to be effectively idle before loading.

It runs capture for both arms, then replay for both arms, then prints `summary.json`.
Per-rank records land in `records/`. Every mode runs at `Q4_CACHE_CAPACITY=1048576`; the
variable is an input so the pinned capacity is visible in the launch, not buried in the
tool.

[`harness/probe.sh`](harness/probe.sh) is the stability probe: one arm, one fresh process,
no state written, one JSON record. Repeating it is what produced
[`stability.json`](stability.json). Its first version skipped the per-cut decode step and
recorded the first token at every cut; those runs were discarded, none of them is
archived, and the fixed branch is guarded by an AST check in the evidence test.

### Two tool versions, both archived

| File | Role |
|---|---|
| [`tool/locus.py`](tool/locus.py) | The pre-probe snapshot, archived when the plan was written. No probe mode, no capacity input. It produced nothing in `records/`. |
| [`tool/locus-probe.py`](tool/locus-probe.py) | The current bytes, archived after the run: capacity input, probe mode, failure-record path. The archived records carry this file's output shape — the pre-probe copy hardcodes a 4,224-token cache and cannot have produced them. |

The second file is a separate name rather than a silent overwrite of the first, so the
bytes the plan was written against are still here and their absence from the run is
visible. `audit.json` carries both digests and says which one can have produced what.

## What is archived, and what is not

Archived: the plan, both tool versions, both harnesses, the arm environments, the six
per-rank JSON records, the stability summary, the four served-path cohorts with their
control record, this page and the audit.

**Not archived:** `.pt` state tensors. They are activations derived from the pinned
weights and are not distributed with the evidence. The tool refuses to read a state file
it did not produce, and the replay validates each one by hash before use.

No host, container, checkpoint or staging path appears in this directory.