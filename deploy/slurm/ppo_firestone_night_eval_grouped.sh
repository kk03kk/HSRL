#!/bin/bash
#SBATCH --exclude=xgpi0
set -euo pipefail
cd "$1"
first=$(( 4 * SLURM_ARRAY_TASK_ID ))
for (( offset=0; offset<4; offset++ )); do
    export SLURM_ARRAY_TASK_ID=$(( first + offset ))
    bash evaluate.sh "$PWD" "$2"
done
