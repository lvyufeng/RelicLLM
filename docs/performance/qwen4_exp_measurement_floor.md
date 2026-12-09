# Measurement floor for Qwen4-35B-A3B prefill on this box

Every optimisation in this area has been accepted or rejected on an A/B of two to five runs.
Five runs of the *same* configuration, with the starting temperature gated, spread 10.5%. That
number is the floor: an A/B cannot resolve anything smaller than it, and several results in the
session's history were read as if it could.

## The measurement

Five runs, identical configuration, identical flags, no code change between them. Each run waits
for GPU 2 to come back to 40 C before starting, so a run does not inherit the previous run's heat.

```
r1      897.2 tok/s  start 40C  end 49C
r2      939.6 tok/s  start 40C  end 50C
r3      908.8 tok/s  start 40C  end 49C
r4      844.1 tok/s  start 40C  end 50C
r5      933.2 tok/s  start 40C  end 49C

median 908.8  mean 904.6  min 844.1  max 939.6  spread 10.5%
```

Standard deviation 38.0 tok/s on a mean of 904.6, which is 4.2%.

## What temperature gating bought

Without the gate, five runs of the same configuration spread 19.1%, and paired A/B differences
alternated sign with a period of two:

```
paired diffs (on - off): -31.9, +153.3, -80.6, +164.3, -59.0
```

That pattern is a warm run following a hot one, not a treatment effect. Gating the start
temperature to 40 C halved the spread. It did not remove it.

## What can and cannot be resolved

Two-sample comparison, alpha 0.05, power 0.8, against a 4.2% coefficient of variation:

| runs per arm | smallest detectable effect |
|---:|---:|
| 5 | 5.4% |
| 10 | 3.8% |
| 20 | 2.7% |

Resolving a 3% effect needs 20 runs per arm, which is 40 runs at about two minutes each.

## What this does to the session's results

| change | effect | verdict |
|---|---:|---|
| prefill chunk 1024 -> 4096 | +38.0% | stands; large and monotonic across five values |
| FP16 row floor 128 -> 1 (decode) | +33.0% | stands |
| MoE slab workspace 64 -> 512 MiB | +10.7% | stands; two independent rounds agreed |
| W4A16 kernel | -24.0% | stands as a rejection |
| device KV budget 64 -> 1024 MiB | +3.2% | **unresolved**; inside the floor |
| index page reuse | +3.2% | **unresolved**; paired differences alternate sign |
| QSA score tile rows 32/128/512 | +1.5% | no effect |
| covered_sparse_gqa | 0.0% | no effect |

The two unresolved rows are not rejections. Index page reuse cut the profiled `attention_qsa`
scope from 264.33 to 192.85 ms/call in a clean prefill-only profile, which is -27% on the scope
and far above the floor -- but the end-to-end tok/s it should produce (+3.2%) is not measurable
at n=5. The scope reduction is real; the end-to-end consequence is not established either way.

## Two things that are not the noise source

**Clock throttling.** An earlier reading showed GPU 2 at 1350 MHz of a 2160 MHz maximum at 77 W,
which looked like a power cap. Sampling *during* a sustained matmul instead shows 1950-1965 MHz
at 259-265 W, with the 260 W limit reached but not throttling. The 1350 MHz figure was the clock
mid-ramp before the load started. There is no permission to lock clocks (`nvidia-smi -lgc`
refuses for a non-root user), so this cannot be removed from the measurement.

**Other processes.** `nvidia-smi --query-compute-apps` shows PIDs 2395 (`sunshine`) and 2821
(`steamwebhelper`) holding GPU memory. Both are on GPU 0 by UUID, not on GPUs 2 and 3, so they do
not affect these runs.

## How to measure here

1. Gate the start temperature to 40 C.
2. Run at least 5 per arm for anything above 6%, 20 per arm for anything near 3%.
3. Interleave the arms rather than running all of one then all of the other.
4. Prefer a profiled scope measurement when the change is local: a scope can move 27% where the
   end-to-end number moves 3%, and only the scope number will clear the floor.
5. State the effect size against the 5.4% floor, not against zero.
