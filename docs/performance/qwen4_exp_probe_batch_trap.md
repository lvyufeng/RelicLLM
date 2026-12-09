# Isolated probes must use the batch the server runs

A probe that times a layer at batch 1 will recommend the wrong branch for a server that runs
`--max-batch-size 4`. This file records the case that cost a round, because the two answers
disagree in sign and both are correct measurements.

## The measurement

`GatedResidual`, the hyper-connection mixer, at decode shape. Real module, real weights, real
dispatch. Two configurations: the FP16 branch (`POCKETLLM_QWEN4_HC_FP16=1`, which cannot use the
fused up-mix kernel because that entry requires BF16 operands) and the BF16 branch (which can).

```
rows=1
  fp16    0.3821 ms/call   x32 = 12.23 ms/token
  bf16    0.2181 ms/call   x32 =  6.98 ms/token     <- 1.75x faster

rows=4
  fp16    0.4038 ms/call   x32 = 12.92 ms/token
  bf16    1.8423 ms/call   x32 = 58.95 ms/token     <- 4.56x slower
```

At one row the BF16 branch wins, because the mixer's GEMMs are so small that the fused kernel's
saved launches matter more than tensor cores. At four rows the FP16 branch wins by a wide margin,
because SM75 has no BF16 tensor-core path at all: the `mix_down` and `block_inject` GEMMs fall to
the FP32 SIMT path and their cost scales with the row count, while the FP16 branch's GEMMs were
already bandwidth-bound at one row and barely move.

## What the server actually measured

Profiled scopes at 4K/128 with `--max-batch-size 4`, `attn_hc` and `mlp_hc` only:

| | attn_hc | mlp_hc | decode |
|---|---:|---:|---:|
| `HC_FP16=1` | 25.22 ms/token | 20.59 ms/token | 5.85-6.07 tok/s |
| `HC_FP16=0` | 100.22 ms/token | 100.47 ms/token | 4.77 tok/s |

Tokens identical in both arms. The 4x scope difference agrees with the rows=4 probe, not the
rows=1 one.

## The rule

**Time at the batch the launcher uses, not at batch 1.** The serving path is
`--max-batch-size 4 --enable-batching`, so a decode step carries four rows through every GEMM.
`tests/probe_*` scripts that build `[1, 1, hidden]` activations are measuring a shape the server
never runs.

Where a probe cannot easily match the serving shape -- anything behind a TP rank, a captured graph
or a scheduler -- the profiled scope on a real run is the fallback. That is the method that
resolved index page reuse and the load-time FP16 conversion, and it is why those two are accepted
on scope evidence rather than on end-to-end throughput, which this box cannot resolve below 5.4%.

## Related traps on this box

- **The phase profile adds a device sync per boundary.** At decode that sync is comparable to the
  work, so `attention_projection` read 15.91 ms/token where the same four GEMMs measure 4.33.
  Ablate instead.
- **Weight casts are not free and do not cache themselves.** `prefill_linear` casting a 32 MiB
  weight per call measured 3.78x slower than the same GEMM with the weight already FP16.
- **Clocks read mid-ramp look like throttling.** 1350 MHz of 2160 before a run; 1950 MHz at 264 W
  during one.

## `POCKETLLM_QWEN4_QSA_SPLITK_ROWS` does nothing at decode

Measured at 4K/128, two rounds each, tokens identical:

```
decode   off 7.10 / 7.28 tok/s    on 6.86 / 7.24 tok/s
prefill  off 983 / 957            on 935 / 994
attention_qsa scope   off 92.16 ms/token   on 92.81 ms/token
```

The flag is gated behind `row_invariant_verify_enabled(query_rows.shape[1])` in
`_qsa_forward_rows`, and row-invariant verify is off by default. So the whole `splitk_rows` branch
is skipped and execution falls through to `one(query_rows, selection)` -- the same single-row
entry the flag was supposed to replace. It is a speculative-verify path, not a decode path.

## The audit that found the hc kernel

relic-core exports 83 ops and this repository calls 70. The 13 it never calls:

| op | why not |
|---|---|
| `qwen4_exp_hc_down_inject` | **now wired, row-gated -- worth 21% of decode** |
| `qwen4_exp_fp8_act_fast`, `qwen4_exp_fp8_gemv_t_bf16` | FP8; this checkpoint is NVFP4 |
| `qwen4_exp_gated_rms_norm_exact_act` | its own docstring says an on-device oracle is required first |
| `nvfp4_moe_token_stages` | a diagnostic twin of `nvfp4_moe_token_forward` |
| `flashinfer_style_sparse_attn_*`, `fused_decode_sparse_attn_*`, `prefill_sparse_attn_forward` | DeepSeek-V4 sparse attention, not Qwen4 |
| `gguf_*`, `int8_gemm_forward`, `moe_single_token_int8_forward_v2` | other quantisations |

Running that grep is cheap and it found a 21% decode win. Worth repeating after any relic-core
upgrade.

## An isolated stage win can vanish inside the layer

Fusing the four GDN input projections into one row-concatenated GEMM, measured both ways at the
serving batch of 4 rows:

```
isolated, four separate GEMMs   0.1501 ms
isolated, one concatenated      0.0497 ms    3.02x   -> 3.01 ms/token

real layer, four separate       1.0798 / 1.0638 ms
real layer, one concatenated    1.0694 / 1.0776 ms    1.00x
```

The concatenated weight replaces the four rather than sitting beside them, so the bytes read are
identical and only the launch count changes. Back to back with nothing between them, the four
GEMMs expose their launch latency; inside the layer those launches overlap the preceding kernel's
tail and were never a cost to remove.

`POCKETLLM_QWEN4_GDN_IN_PROJ_FUSED` stays off for that reason. The same shape of mistake caught
the depthwise conv rewrite, where cuDNN was already 1.17x from optimal and a hand-written version
measured 3.5x worse.

**The rule this adds to the batch rule:** an isolated stage measurement is a hypothesis. Confirm
it by ablating the *whole* module with the change in place -- cache the stage's output and re-time
the module, which is what `tests/probe_gdn_decode_ablation.py` does. The GDN projections pass that
test (0.08 ms each, 12.26 ms/token for all five) and the concatenation does not.
