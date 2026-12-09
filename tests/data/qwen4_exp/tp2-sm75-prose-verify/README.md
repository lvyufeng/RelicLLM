# Real-prose verification and the 4,300 tok/s re-measurement

The paired prefill study used random token IDs. Those say nothing about whether a
configuration still answers an ordinary question, and they cannot expose a defect that only
a length other than 4,096 reaches. This directory records the test that asked both, found a
crash, and then cleared it.

**Untimed.** The prose wall times are a reading of what the two servers did, not a
benchmark. The 4K/128 numbers are single-run records kept beside the archived value
*because* that value no longer reproduces. Nothing here adds a row to any timing table, and
the 384-ID gate stays unpassed and unrelaxed.

## The prompts

Three prompts built from a 1.53M-character Chinese novel on the host, one 6,619-character
excerpt each, with the instruction appended: *continue*, *summarize*, and *answer a
question about the protagonist*. They tokenize to **4,096 / 4,093 / 4,095** tokens, so two
of the three land one or three tokens short of the resident-prefill length — which is where
the defect below lives.

Both configurations received the same prompts, one fresh server process each, with zero
cached tokens, 128 generated tokens and temperature 0.

## Baseline: the original answers in Chinese

| Task | Prompt tokens | Wall time |
|---|---:|---:|
| continue | 4,096 | 22.50 s |
| summarize | 4,093 | 21.61 s |
| answer | 4,095 | 26.62 s |

Coherent Chinese on all three: the continuation stays in the novel's scene and voice, the
summary lists the plot beats, and the answer names the protagonist and his journey. This is
the reference reading, and it is what "still generates ordinary text" means below.

## The defect this test found

The dense-reader configuration **crashed** on the 4,093-token prompt:

- HTTP 503, no tokens returned;
- both TP ranks exited with an `AssertionError` at
  `relic_core/kernels/qsa_dense_reader_sm75.py:75`, *"the dense QSA reader is built for the
  measured Qwen4 TP2 prefill shapes only"*;
- the staged reader accepts only row counts **64, 1984 and 2048** — the widths the paired
  4,096-token study happened to produce. A prompt one token short of 4,096 ends in a span
  of **1983 or 1981**, which the plan does not name, so the assertion fires instead of
  falling back.

The 4,096-token prompt itself completed on that build in 107.6 s. That figure is a report
from the run session: no client payload for it survived the crash, so it is not archived as
a payload.

This is **a defect found by the test**, recorded as such. It is not a passed gate, and the
configuration was not promoted on the strength of the 4,096-token case that happened to
work.

## The fallback, and what it produces

A span the reader plan does not name now keeps the pinned sparse reader instead of raising.
After that change:

| Task | Wall time | Output |
|---|---:|---|
| continue | 35.35 s | coherent continuation, same scene and voice |
| summarize | 34.04 s | three-point summary of the excerpt |
| answer | 34.13 s | answer naming the protagonist and his journey |

All three run at 128 completion tokens with zero cached tokens and the same prompt hashes as
the baseline. The crash did not recur on the two prompts that had been one and three tokens
short.

## Speed: 4,316.0 this run, beside an archive that no longer reproduces

The 4,096-token random-ID case measured **4,315.99 tok/s** in this run. The archived pair is
**4,322.84 / 4,333.74**. A control rerun of the same staged snapshot through its own launch
script gave **4,126.17 tok/s** — and its prompt-3 sequence is one the original never
emitted.

| Run | Input tok/s |
|---|---:|
| archived pair | 4,322.84 / 4,333.74 |
| this verification (bench4) | 4,315.99 |
| control, stamped snapshot | 4,126.17 |
| two other fresh runs | 4,253.98 / 4,352.95 |

The archived figures describe those two runs. Neither the speed nor the IDs reproduce: the
fresh runs spread over roughly 4,126–4,353 tok/s and disagree on the generated sequences.

## Acceptance, stated without relaxing the gate

**What is accepted.** Ordinary generation: on the same real prose, after the fallback, the
dense-reader configuration produces coherent Chinese on all three tasks and still runs the
4,096-token case at the archived speed class. That is the basis for judging the generated
tokens sound.

**What is not accepted.** Identity with the original. Fresh runs of the configuration emit
sequences the original never emitted — most clearly prompt 3, where the archive, this
verification's control and a third run all differ — and the 4,093-token crash was a real
defect that had to be fixed rather than a measurement artefact.

**The gate.** The 384-ID gate against the single archived cohort stays **unpassed and
unrelaxed**: no candidate is promoted, no table row is added, and nothing here restates the
gate. Prompt 2 still forked at ID 5 and prompt 3 still splits across processes.

## What is archived, and what is not

Archived: the three prompt records, the baseline and post-fallback prose runs, the four
4K/128 client records, the crash log, the three tools, this page and the audit.

The three tools are archived with their host paths replaced by environment inputs
(`NOVEL_TXT`, `PR_VERIFY_ROOT`, `RELICLLM_BASE`, `QWEN4_CKPT`, `QWEN4_TOKENIZER`, `PY`,
`EXT_DIR`); the arithmetic and request shape are unchanged, and `audit.json` records both the
original and the archived digest of each file.

**Not archived:** the novel itself, any checkpoint, and any `.pt` state. No host, container,
checkpoint or staging path appears in this directory as an absolute path.