#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../training"
repo="$(cd ../.. && pwd)"
export PYTHONPATH="$repo/vggt-omega_train:$PWD:${OMEGA_DEPS:-$repo/work_dirs/omega_train_env}${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=, read -ra cards <<< "$ASCEND_RT_VISIBLE_DEVICES"
for id in "${cards[@]}"; do
    [[ "$id" =~ ^[0-7]$ ]] || { echo "Unexpected device $id" >&2; exit 1; }
done
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1
export HCCL_IF_BASE_PORT="${HCCL_IF_BASE_PORT:-52100}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-auto}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
exec "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc-per-node="${#cards[@]}" \
    launch.py --config "${OMEGA_CONFIG:-scannet_lora_ft}" "$@"
