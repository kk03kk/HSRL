#!/bin/bash
#SBATCH -p normal
#SBATCH -C xcni
#SBATCH -c 8
#SBATCH --mem=6G
#SBATCH -t 00:50:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
work=$PWD
sha256sum --quiet -c campaign.sha256
for stage in 1 2 3; do test -s "seg$stage/endpoint.json"; done
case "${1:?evaluate or score}" in
 evaluate)
    lane=${SLURM_ARRAY_TASK_ID:?}
    (( lane >= 0 && lane < 8 ))
    for stage in 1 2 3; do
        SLURM_SUBMIT_DIR="$work/seg$stage" bash "$work/seg$stage/eval.sh" evaluate
    done
    ;;
 score)
    for stage in 1 2 3; do
        if [[ ! -s "$work/seg$stage/paired-results.json" ]]; then
            SLURM_SUBMIT_DIR="$work/seg$stage" bash "$work/seg$stage/eval.sh" score
        fi
    done
    runtime="$HOME/projects/HSRL/artifacts/audits/37.2-action-rules-150-RwprjuQ9"
    bash "$runtime/run.sh" "$runtime" "$work/compare_segments.py" "$work"
    ;;
 *) exit 2 ;;
esac
