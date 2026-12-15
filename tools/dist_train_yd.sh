#!/usr/bin/env bash

CONFIG=$1
shift

# MA preset envs
MASTER_HOST="$VC_WORKER_HOSTS"
MASTER_ADDR="${VC_WORKER_HOSTS%%,*}"
NNODES="$MA_NUM_HOSTS"
NODE_RANK="$VC_TASK_INDEX"
NGPUS_PER_NODE="$MA_NUM_GPUS"

# 自定义端口
MASTER_PORT=38888

# Python 脚本
PYTHON_SCRIPT="$(dirname "$0")/train.py"

export HCCL_WHITELIST_DISABLE=1
export HCCL_CONNECT_TIMEOUT=180
export PYTHONPATH="$(dirname "$0")/..:${PYTHONPATH}"

# Opt-in only. Pick a node-local directory in the job's run_modelarts.sh.
if [[ -n ${V4T_TAR_ROOT:-} && ${V4T_TAR_READ_MODE:-full} == full && -n ${V4T_TAR_CACHE_ROOT:-} ]]; then
    cache_dir=$(readlink -m -- "$V4T_TAR_CACHE_ROOT")
    parent=$cache_dir
    while [[ -n $parent && ! -e $parent ]]; do parent=$(dirname -- "$parent"); done
    fs=$(stat -f -c %T -- "$parent" 2>/dev/null)
    if [[ $V4T_TAR_CACHE_ROOT != /* || -z $fs || $cache_dir == /v4t-obs* ||
          $fs == nfs* || $fs == fuse* || $fs == cifs || $fs == tmpfs ]] ||
        ! mkdir -p -- "$cache_dir" || [[ ! -w $cache_dir ]]; then
        echo "TAR cache needs a writable local directory. Using full reads." >&2
        unset V4T_TAR_CACHE_ROOT
    else
        echo "TAR cache: node=$NODE_RANK dir=$cache_dir max=${V4T_TAR_CACHE_GB:-96}GiB reserve=${V4T_TAR_CACHE_RESERVE_GB:-20}GiB"
        df -hT -- "$cache_dir" || true
    fi
fi

python -m torch.distributed.run \
    --nnodes="$NNODES" \
    --node_rank="$NODE_RANK" \
    --nproc_per_node="$NGPUS_PER_NODE" \
    --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    "$PYTHON_SCRIPT" \
    "$CONFIG" \
    --launcher pytorch \
    "$@"
