# Qwen4-35B-A3B NVFP4 on two RTX 2080 Ti: reference provenance

The **2674 prefill / 413 decode tok/s** result is a real, attributed community report for **Qwen4-35B-A3B NVFP4**, not the Qwen3.8-27B FP8 result. The [pinned 2×2080 Ti profile](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/a7009b18fedbe0bbe69ff560c27bd4fd005cd066/profiles/2x2080Ti/README.md#qwen4-35b-a3b) credits `t_h_e_c_h_e_f`: two NVLinked 22 GiB cards, one stream configured for 524,288 tokens, 4,096 input / 128 output. The profile distinguishes community measurements from the project's own reproduction. It also reports 2057 / 352 tok/s for 32K/512; that is a different workload.

An earlier local search used an old checkout and concluded this model was unsupported. That conclusion was incorrect. The current reference for this comparison is manager tag `v0.3.4-post1`, commit `a7009b18fedbe0bbe69ff560c27bd4fd005cd066`, running the `vllm-2080ti:0.3.4-post1-vllm0.34.0` image. The earlier Qwen3.8 figures are not a baseline for this model.

## Local comparison

The local reference served exactly the `Qwen4-35B-A3B-NVFP4-7d83fac3` checkpoint on the same two physical cards as RelicLLM. With identical client-generated token IDs, no cache hits, 4,096 input / 128 output, three timed single requests after warmup and profiling disabled, its median prefill rate was **3169 tok/s** for autoregressive execution and **2948 tok/s** for DFlash2 with seven draft tokens. These are local results, not a revision of the community numbers.

For both the end-to-end measurements and the separate, prefill-only CUDA traces, see the [paired TP2 prefill study](../performance/qwen4_tp2_prefill_1to1.md). The benchmark compares the same inputs, not just a shared prompt length; agreement on input does not imply identical generated tokens.
