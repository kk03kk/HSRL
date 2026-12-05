#!/bin/bash
#SBATCH --exclude=xgpi0
set -euo pipefail
cd "$1"
shift
py="$HOME/projects/HSRL/artifacts/warband/37.2-20261127/ppo-mainline-20261129-192/env/venv/bin/python"
export PYTHONPATH="$PWD/package" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "$py" -Bu "$@"
