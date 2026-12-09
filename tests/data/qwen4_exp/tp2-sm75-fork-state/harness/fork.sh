#!/usr/bin/env bash
# Untimed fork-state exchange. One model per torchrun; no HTTP server and no reference container.
#
# Every path is an input, so this file carries no host layout. Set these first:
#   PY             interpreter with torch and relic-core installed
#   CKPT           pinned Qwen4-35B-A3B NVFP4 checkpoint directory
#   BASE           run root holding deps/ and hf-modules/
#   SOURCE_BASE    staged runtime tree for the base arm
#   CORE_BASE      staged relic-core tree for the base arm
#   SOURCE_ORDER   staged runtime tree for the order-check arm
#   CORE_ORDER     staged relic-core tree for the order-check arm
#   EXT_DIR        prebuilt extension cache
#   SNAPSHOT_ROOT  writable staging root for records/, logs and hardware.csv
# The two staged runtimes must match the release records in ../../tp2-sm75-prefill-1to1;
# the capture refuses to run when a POCKETLLM_* value disagrees with the launch manifest.
set -euo pipefail
: "${PY:?}" "${CKPT:?}" "${BASE:?}" "${SOURCE_BASE:?}" "${CORE_BASE:?}"
: "${SOURCE_ORDER:?}" "${CORE_ORDER:?}" "${EXT_DIR:?}" "${SNAPSHOT_ROOT:?}"
D=$(dirname "$(realpath "$0")")

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3
export OMP_NUM_THREADS=4 GLOO_SOCKET_IFNAME=lo NCCL_DEBUG=WARN
export HF_MODULES_CACHE="$BASE/hf-modules" PYTHONDONTWRITEBYTECODE=1
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.4} TORCH_CUDA_ARCH_LIST=7.5
export MAX_JOBS=2 TORCH_EXTENSIONS_DIR="$EXT_DIR"
export PATH="$CUDA_HOME/bin:$PATH"
unset PIPELINE_PARALLEL_SIZE PIPELINE_PARALLEL_RANK WORLD_SIZE RANK LOCAL_RANK MASTER_ADDR MASTER_PORT
unset TP_RANK TP_SIZE POCKETLLM_DEVICE_IDS POCKETLLM_QWEN4_ARGMAX_EXCHANGE POCKETLLM_QWEN4_GREEDY_MARGIN

mkdir -p "$SNAPSHOT_ROOT/records"
# The two physical cards are shared with other work; hold the same exclusion lock the
# benchmark runner uses and require both cards to be effectively idle before loading.
exec 9>"$HOME/.qwen4-nvlink-benchmark.lock"; flock -w 30 9
used=$(nvidia-smi -i 2,3 --query-gpu=memory.used --format=csv,noheader,nounits)
idle=0; while read -r mib; do (( mib < 150 )) && idle=$((idle+1)); done <<<"$used"
(( idle == 2 ))
nvidia-smi -i 2,3 --query-gpu=index,pci.bus_id,uuid,memory.used --format=csv,noheader > "$SNAPSHOT_ROOT/hardware.csv"

for mode in capture replay; do
  for arm in base order-check-a; do
    # shellcheck source=/dev/null
    source "$D/$arm.env"
    if [[ $arm == base ]]; then SRC=$SOURCE_BASE; CORE=$CORE_BASE; else SRC=$SOURCE_ORDER; CORE=$CORE_ORDER; fi
    export PYTHONPATH="$SRC:$BASE/deps:$CORE"
    printf 'Start %s %s\n' "$mode" "$arm"
    "$PY" -m torch.distributed.run --standalone --nproc_per_node=2 "$D/../tool/locus.py" "$mode" \
      --sample 2 --a base --b order-check-a --arm "$arm" \
      --bundle "$D/../../tp2-sm75-prefill-1to1" --out "$SNAPSHOT_ROOT/records" --checkpoint "$CKPT" \
      > "$SNAPSHOT_ROOT/log-$mode-$arm.txt" 2>&1 \
      || { printf 'Failure in %s %s; log in %s\n' "$mode" "$arm" "$SNAPSHOT_ROOT/log-$mode-$arm.txt"; exit 1; }
  done
done
"$PY" -B "$D/../tool/locus.py" summarize --sample 2 --a base --b order-check-a \
  --bundle "$D/../../tp2-sm75-prefill-1to1" --out "$SNAPSHOT_ROOT/records" | tee "$SNAPSHOT_ROOT/summary.json"