#!/bin/bash
# The fastest replicated configuration measured on this pair of 2080 Ti cards.
#
# Every flag here corresponds to something vLLM-2080Ti does on SM75. Together they took an
# exclusive single-lane 8,128-token prefill from 199.9 tok/s to ~630 tok/s (TTFT 40.7 s to
# ~12.9 s). What each one is for:
#
#   POCKETLLM_QWEN4_QSA_UNION_DENSE=exact
#       Score the whole QSA tile against its staged union bank once, instead of once per query
#       row. The eager block's `einsum("rkgd,rskd->rkgs")` keeps `r` on both operands, so it is
#       `rows` independent M=1 products at 0.6% of peak. This makes M = rows*groups, keeps the
#       eager value-reduction order, and is bit-identical to the loop it replaces.
#
#   POCKETLLM_QWEN4_NVFP4_GROUPED_MIN_ROWS=5
#       Run the experts as dequantize-to-FP16 tensor-core GEMMs instead of the per-row FP32
#       dispatch (`grid.z = rows`, no tensor core). Measured 17.57 -> 9.58 ms per layer-call.
#       NOTE: this changes MoE numerics (FP32 SIMT -> FP16 inputs with FP32 accumulate), so it
#       is an opt-in and not a default.
#
#   POCKETLLM_QWEN4_DEVICE_KV_MIB=64
#       Keep a device shadow of the live K/V so sparse staging is a device-to-device gather
#       instead of a host round trip. Measured the attention scope 22.33 -> 11.50 ms/call.
#
#   --prefill-chunk-tokens 4096
#       How many prompt rows one prefill step carries. The NVFP4 unpacking cost is per expert and
#       not per row -- 128 experts x 3 projections is 1 GiB written whatever the row count -- so a
#       wider chunk amortizes it. Measured at a 4,096-token prompt: 481.7 tok/s at 512, 542.3 at
#       1,024, 733.9 at 2,048 and 854.1 at 4,096, with the moe scope falling 9.58 -> 5.65 ms/call.
#       vLLM-2080Ti runs MAX_BATCHED_TOKENS=2048 for the same reason.
#
#   POCKETLLM_QWEN4_DENSE_FP16=1, POCKETLLM_QWEN4_HC_FP16=1, POCKETLLM_QWEN4_HC_FP16_CACHE=1
#       Run the dense and hyper-connection GEMMs in FP16. On sm_75 `mma.sync` takes FP16 or
#       INT8 and nothing else, so a BF16 GEMM cannot reach the tensor core: measured 3.3-5.8
#       TFLOPS for BF16 against 41.3 for FP16, which is the card's peak. attn_hc went 3.98 ->
#       1.53 ms/call and mlp_hc 3.92 -> 1.30. The model keeps its BF16 storage and only the
#       GEMM operand is cast, so the weights and the residual stream are unchanged.
set -uo pipefail
r=${RELICLLM_ROOT:-/mnt/data2/relicllm-qwen4-validation.oqWdEwFs}
export PYTHONPATH="$r/source-long:$r/deps:$r/relic-core"
export HF_MODULES_CACHE="$r/hf-modules"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2,3
export OMP_NUM_THREADS=4
export WORLD_SIZE=1 RANK=0 LOCAL_RANK=0
export GLOO_SOCKET_IFNAME=lo
export NCCL_DEBUG=WARN
export POCKETLLM_QWEN4_NVFP4_EXACT_FAST=1
export POCKETLLM_QWEN4_NVFP4_GROUPED_MIN_ROWS=5
# The grouped prefill unpacks a slab of experts at a time, and the slab is sized by this
# ceiling. At the 64 MiB default only 7 experts fit per slab, so 128 experts became 19 slabs
# per layer-call, each one ending in an index read-back that synchronizes the device and a tile
# list copied back to it -- 760 of those across a 40-layer prefill. 512 MiB fits 58 experts per
# slab, which is 3 slabs. Measured at a 4,096-token prompt, two independent rounds: 785.9 ->
# 908.3 and 892.3 -> 950.2 tok/s. Beyond 512 the gain disappears (2,048 measured 928.5), so
# this is the knee rather than the largest value that fits.
export POCKETLLM_QWEN4_NVFP4_GROUPED_WORKSPACE_MIB=512
export POCKETLLM_QWEN4_DEVICE_KV_MIB=64
# Share one widened index page across the query tiles that can see it, instead of re-reading and
# re-scoring it per tile. Clean prefill-only profiles at a 4,096-token prompt: attention_qsa
# 264.33 -> 192.85 ms/call, which is -27% on the scope and well clear of this box's 5.4%
# end-to-end measurement floor. The end-to-end tok/s it should produce (+3.2%) is *not*
# resolvable at five runs per arm -- see docs/performance/qwen4_exp_measurement_floor.md -- so
# the scope number is the evidence, not the throughput.
export POCKETLLM_QWEN4_QSA_REUSE_INDEX_PAGES=1
export POCKETLLM_QWEN4_DENSE_FP16=1
export POCKETLLM_QWEN4_HC_FP16=1
export POCKETLLM_QWEN4_HC_FP16_CACHE=1
# The fp16 arms of the hc and dense paths were behind a 128-row floor, which a decode step
# never reaches: a one-token step has rows = 1 * hc_count = 4. So decode ran the BF16 GEMMs at
# 3.3-5.8 TFLOPS while prefill ran FP16 at 41.3, and the flags above bought decode nothing.
# Lowering the floor measured 4.46 -> 5.93 decode tok/s with identical generated ids.
export POCKETLLM_QWEN4_HC_FP16_MIN_ROWS=1
export POCKETLLM_QWEN4_DENSE_FP16_MIN_ROWS=1
# Convert the dense projections to FP16 at load instead of casting them per call. SM75 has no
# BF16 tensor-core path, so `prefill_linear` was casting the weight on every call -- 32 MiB for
# the GDN input projections, which measured 0.4493 ms against 0.1187 ms with the weights already
# FP16. Real GDN layer at decode: 1.0784 -> 0.9711 ms/call, and the profiled `attention_gdn`
# scope 36.53 -> 34.25 ms/token. Converting at load keeps one copy rather than two, which is why
# it does not OOM the way a per-call cache would: those copies are 1.1 GiB on a 21.48 GiB card.
export POCKETLLM_QWEN4_DENSE_FP16_LOAD=1
# relic-core ships `qwen4_exp_hc_down_inject` -- mix_down, its silu and the inject gate in one
# launch -- and this repository never called it. It is BF16, so it competes with the FP16
# tensor-core path rather than replacing it, and which one wins flips with the row count:
# at 4 decode rows it is 0.0811 ms against 0.4016 ms, and at 4,096 prefill rows it is 2.3x slower
# because SM75 has no BF16 tensor-core path. Ungated it cost 997 -> 486 tok/s of prefill.
# Row-gated at 16, measured at 4K/128: decode 5.87/5.91 -> 7.03/7.20 tok/s, prefill unchanged,
# attn_hc 25.75 -> 11.97 and mlp_hc 21.06 -> 8.47 ms/token, tokens identical.
export POCKETLLM_QWEN4_HC_DOWN_INJECT_FUSED=1
export POCKETLLM_QWEN4_HC_DOWN_INJECT_FUSED_MAX_ROWS=16
unset PIPELINE_PARALLEL_SIZE PIPELINE_PARALLEL_RANK MASTER_ADDR MASTER_PORT TP_RANK TP_SIZE
unset POCKETLLM_DEVICE_IDS POCKETLLM_QWEN4_VERIFY_ROW_INVARIANT POCKETLLM_QWEN4_SKIP_REDUCE
unset POCKETLLM_QWEN4_INDEXER_BUDGET POCKETLLM_NVFP4_A4 POCKETLLM_QWEN4_PREFILL_KV_STAGE_MIB
unset POCKETLLM_QWEN4_QSA_PHASE_PROFILE POCKETLLM_QWEN4_PROFILE POCKETLLM_QWEN4_PROFILE_TREE
unset POCKETLLM_QWEN4_QSA_SCORE_TILE_ROWS
cd "$r/source-long"

exec /home/lvyufeng/miniconda3/envs/deepseek/bin/python -u -m relicllm serve \
  --model /mnt/data2/RelicLLM-checkpoints/Qwen4-35B-A3B-NVFP4-7d83fac3 \
  --tokenizer-path /mnt/data2/RelicLLM-checkpoints/Qwen4-35B-A3B-tokenizer-c06f0c19 \
  --served-model-name Qwen/Qwen4-35B-A3B \
  --backend qwen4_exp --device cuda \
  --tensor-parallel-size 2 --tensor-parallel-master-addr 127.0.0.1 \
  --max-batch-size 4 --enable-batching --expert-nvfp4 \
  --max-model-len 1048576 --prefill-chunk-tokens "${PREFILL_CHUNK:-4096}" \
  --no-enable-prefix-caching \
  --host 127.0.0.1 --port "${PORT:-33531}" --tensor-parallel-startup-timeout 600