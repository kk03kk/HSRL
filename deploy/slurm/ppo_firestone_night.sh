#!/bin/bash
#SBATCH --exclude=xgpi0
set -euo pipefail
cd "$1"
project="$HOME/projects/HSRL"
release="$project/artifacts/audits/37.2-official-258741-SgCc8Jbh"
py="$project/artifacts/warband/37.2-20261127/ppo-mainline-20261129-192/env/venv/bin/python"
export PYTHONPATH="$release/package" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HSRL_ROUND_CUTOFF_UNIX=$(( $(date +%s) + 10560 ))
exec 9>"$PWD/run.lock"
flock -n 9
sha256sum --quiet -c training-inputs.sha256
nvidia-smi --query-gpu=name,memory.total,mig.mode.current --format=csv,noheader
if [[ "$2" == smoke ]]; then
    "$py" -Bu ppo_firestone_night.py "$PWD" 1 --smoke
    exec "$py" -Bu ppo_firestone_night.py "$PWD" 2 --smoke
fi
exec "$py" -Bu ppo_firestone_night.py "$PWD" "$2"
