#!/usr/bin/env bash
# Launch from a working directory outside the source tree, with a matching installed wheel.
set -euo pipefail
work=${1:?usage: bash run_m31_prefill.sh WORK_DIR RUN_ID [accuracy|perf|timer] [balanced|random|skewed] [BS,...]}
tag=${2:?supply a fresh run ID}
mode=${3:-perf}
routing=${4:-balanced}
bs=${5:-4096}
[[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
mkdir -p "$work"
work=$(cd "$work" && pwd)
cd "$work"
export DEEPEP_MEGAMOE_BACKEND=urma HCCL_OP_EXPANSION_MODE=AIV DEEPEP_MEGAMOE_URMA_LOG=1
export DEEPEP_MEGAMOE_URMA_CLOS=${DEEPEP_MEGAMOE_URMA_CLOS:-1}
export PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR="$work/tmp" ASCEND_CACHE_PATH="$work/cache" MEGAMOE_URMA_JIT_CACHE_DIR="$work/jit"
export ASCEND_PROCESS_LOG_PATH="$work/logs/$tag" SHMEM_LOG_PATH="$work/shmem/$tag"
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-2048} HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-160}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MASTER_ADDR=127.0.0.1
: "${MASTER_PORT:?select a free local port}" "${SHMEM_PORT:?select a distinct free local port}"
[[ $MASTER_PORT != "$SHMEM_PORT" ]] || exit 2
export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:$SHMEM_PORT
mkdir -p "$TMPDIR" "$ASCEND_CACHE_PATH" "$MEGAMOE_URMA_JIT_CACHE_DIR" "$work/logs" "$work/shmem"
mkdir "$work/logs/$tag" "$work/shmem/$tag"
IFS=, read -ra cards <<<"${ASCEND_RT_VISIBLE_DEVICES:?select four physical cards on one board}"
[[ ${#cards[@]} -eq 4 ]] || exit 2
opts=()
case "$mode" in
    accuracy) ;;
    perf|timer)
        opts+=(--eager --cache-flush-lib "${CACHE_FLUSH_LIB:?build the cache flush helper first}")
        if [[ $mode == timer ]]; then opts+=(--timer); fi
        mode=perf ;;
    *) exit 2 ;;
esac
snapshot="$work/logs/$tag/devices.txt"
npu-smi info | tee "$snapshot"
declare -A seen
for card in "${cards[@]}"; do
    [[ "$card" =~ ^[0-9]+$ && -z ${seen[$card]:-} ]] || exit 2
    seen[$card]=1
    grep -Eq "\| +$card +\| +Ascend950DT +\| +OK " "$snapshot" || exit 61
    grep -q "No running processes found in NPU $card " "$snapshot" || exit 62
done
python -m torch.distributed.run --nproc-per-node=4 --master-port="$MASTER_PORT" \
    -m deep_ep_experimental.megamoe.benchmark --config minimax_m31_prefill --bs-values "$bs" \
    --mode "$mode" --input bf16 --check-tokens 0 --routing "$routing" --golden-dir "$work/golden" \
    --output-dir "$work/out/$tag" "${opts[@]}" 2>&1 | tee "$work/logs/$tag/launch.log"
