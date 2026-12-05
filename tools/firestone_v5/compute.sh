#!/bin/bash
#SBATCH --exclude=xgpi0
set -euo pipefail
root=$1
task=$2
shift 2
cd "$root"
case "$task" in
    bank) exec bash run.sh "$root" evaluate.py bank 1880 "$SLURM_ARRAY_TASK_ID" ;;
    reward) exec bash run.sh "$root" evaluate.py reward "$1" "$SLURM_ARRAY_TASK_ID" ;;
    independent) exec bash run.sh "$root" evaluate.py independent "$1" "$SLURM_ARRAY_TASK_ID" --environment "$2" ;;
    cpu|benchmark) exec bash run.sh "$root" evaluate.py "$task" ;;
    field) exec bash run.sh "$root" accept.py field ;;
    select-reward) exec bash run.sh "$root" accept.py reward ;;
    promote) exec bash run.sh "$root" accept.py promote ;;
    control)
        exec 9>"$root/control-A.lock"
        flock -n 9
        bash run.sh "$root" train.py A smoke --v4-control
        exec bash run.sh "$root" train.py A probe --v4-control ;;
    probe|verify|segment)
        arm=$1
        shift
        exec 9>"$root/$arm.lock"
        flock -n 9
        if [[ "$task" == probe ]]; then
            bash run.sh "$root" train.py "$arm" smoke
            exec bash run.sh "$root" train.py "$arm" probe
        fi
        exec bash run.sh "$root" train.py "$arm" "$task" "$@" ;;
    *) exit 2 ;;
esac
