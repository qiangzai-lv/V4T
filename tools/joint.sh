#!/usr/bin/env bash
# Prefer the trainable Omega implementation over V4T's inference-only copy.
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/vggt-omega_train:$PWD/vggt-omega_train/training:${OMEGA_DEPS:-$PWD/work_dirs/omega_train_env}:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=1
exec python -P "$@"
