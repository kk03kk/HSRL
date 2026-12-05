#!/bin/bash
#SBATCH --exclude=xgpi0
set -euo pipefail
root=$1
arm=$2
mode=$3
shift 3
cd "$root"
exec 9>"$root/$arm.lock"
flock -n 9
if [[ "$mode" == qualify ]]; then
  bash run.sh "$root" train.py "$arm" smoke
  exec bash run.sh "$root" train.py "$arm" probe
fi
exec bash run.sh "$root" train.py "$arm" "$mode" "$@"
