# Test baseline on the 2080 Ti box, 2026-12-06

`tests/baseline_failures.txt` lists 2 node ids. A full run with 4 GPUs visible fails 60.
This file records why the difference is not a regression from this session's work.

## The 60

| module | count | cause |
|---|---:|---|
| `test_mimo_prefix_cache.py` | 17 | `RuntimeError: w1/w3 scale K must equal dim/16` |
| `test_moe_multi_token_fp4.py` | 13 | same |
| `test_models_mimo_v2_prefill.py` | 13 | same |
| `test_models_mimo_v2_device_experts.py` | 7 | same |
| `test_models_mimo_v2_ep.py` | 5 | same |
| `test_models_mimo_v2_device_model.py` | 4 | same |
| `test_qwen4_exp_real_checkpoint.py` | 1 | OOM, see below |

The 59 MiMo/MoE failures all raise the same shape check from relic-core's
`moe_multi_token_fp4_forward`:

```
TORCH_CHECK(w1s.size(2) == dim / 16 && w3s.size(2) == dim / 16,
            "w1/w3 scale K must equal dim/16");
```

The MiMo side supplies `dim/32` scale groups. That is a contract mismatch between
`relicllm/models/mimo_v2/` and relic-core's fp4 path.

## Why this session did not cause them

**No changed file is on their import path.** Every file modified this session is under
`relicllm/models/qwen4_exp/` (plus `relicllm/backends/qwen4_exp_backend.py`). The six MiMo
modules import `relicllm.models.mimo_v2`, `relicllm.components.moe` and
`relicllm.api`/`relicllm.backends.mimo_backend` — none of which were touched.

**The failing kernel was never recompiled.** relic-core was rebuilt to add the W4A16 binding.
Its `build/temp.../cuda_kernel_impl.o`, which holds the fp4 MoE implementation, is still dated
2026-12-04 07:28 — the rebuild compiled `qwen4_exp_w4a16.cu` and relinked, it did not recompile
the MiMo translation unit.

**The check string is in the pre-rebuild binary too.**

```
$ strings build/lib.linux-x86_64-cpython-311/cuda_kernel...so | grep -c "w1/w3 scale K must equal dim/16"
1
$ strings build/extensions/cuda_kernel...so | grep -c "w1/w3 scale K must equal dim/16"
1
```

Running the MiMo modules against the pre-rebuild `.so` fails the same way (29 failed, 25 passed
on three of the modules).

## The one Qwen4 failure is a capacity limit

`test_tp4_matches_single_rank_on_real_weights` builds **five** float32 copies of a 35B model —
one single-rank reference and four TP4 shards — all on `cuda:0`:

```python
device = "cuda:0"
dtype = torch.float32
single = build_heterogeneous(tc, checkpoint, device=device, dtype=dtype, rank=0, world_size=1)
shards = [build_heterogeneous(tc, checkpoint, device=device, dtype=dtype, rank=r, world_size=4, ...)
          for r in range(4)]
```

It reaches 20.30 GiB allocated on a 21.48 GiB card and then fails allocating a 608 MiB `lm_head`
shard. It fails identically with `builder.py` restored from `HEAD`, which is the check that
settles it — this session's `builder.py` change only adds the `expert_nvfp4` branch, and the test
never sets `expert_nvfp4`.

## Fixed this session

`tests/test_triage_ladder.py::test_an_unlistable_sibling_does_not_turn_the_search_into_a_crash`
is in the baseline and now passes.

`tests/test_qwen4_tiered_qsa_decode.py::test_held_output_is_not_overwritten_by_another_call`
was failing and now passes. It asserted `got.stride() == want.stride()` where `want` was a
`clone()` of `got`; `clone()` on a non-contiguous view normalises the layout, so the assertion
could never hold for the stride-2 `[1, S, H, D]` slices the stager returns. It reported
`(352, 32, 8, 1)` against `(176, 16, 8, 1)` on identical values. The test now captures the layout
before cloning and compares against that.

## Current numbers

`4206 passed, 60 failed, 50 skipped, 31 subtests passed` with 4 GPUs visible.
`2021 passed, 1 failed` for `-k qwen4`.
