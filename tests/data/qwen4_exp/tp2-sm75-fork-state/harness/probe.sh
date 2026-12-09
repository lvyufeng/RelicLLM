#!/usr/bin/env bash
# One arm, one fresh process, one record. Repeated by the caller to measure run-to-run stability.
set -euo pipefail
: "${PY:?}" "${CKPT:?}" "${BASE:?}" "${SRC:?}" "${CORE:?}" "${EXT_DIR:?}" "${BUNDLE:?}" "${OUT:?}" "${ARM:?}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3 OMP_NUM_THREADS=4 GLOO_SOCKET_IFNAME=lo NCCL_DEBUG=WARN
export HF_MODULES_CACHE="$BASE/hf-modules" PYTHONDONTWRITEBYTECODE=1
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.4} TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS=2 TORCH_EXTENSIONS_DIR="$EXT_DIR"
export PATH="$CUDA_HOME/bin:$PATH"
unset PIPELINE_PARALLEL_SIZE PIPELINE_PARALLEL_RANK WORLD_SIZE RANK LOCAL_RANK MASTER_ADDR MASTER_PORT TP_RANK TP_SIZE
unset POCKETLLM_DEVICE_IDS POCKETLLM_QWEN4_ARGMAX_EXCHANGE POCKETLLM_QWEN4_GREEDY_MARGIN
D=$(dirname "$(realpath "$0")"); mkdir -p "$OUT"
# shellcheck source=/dev/null
source "$D/$ARM.env"
export PYTHONPATH="$SRC:$BASE/deps:$CORE"
"$PY" -m torch.distributed.run --standalone --nproc_per_node=2 "$D/tool/locus.py" probe \
  --sample 2 --a base --b order-check-a --arm "$ARM" --bundle "$BUNDLE" --out "$OUT" --checkpoint "$CKPT" \
  > "$OUT/log.txt" 2>&1 || { printf 'probe failed for %s; see %s\n' "$ARM" "$OUT/log.txt"; exit 1; }
