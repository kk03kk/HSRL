#!/bin/bash
#SBATCH --exclude=xgpi0,xgpi11
set -euo pipefail

mode=${1:?train, evaluate or score}
work=$(realpath "${2:?Frozen run directory}")
execution=${3:-baseline}
cd "$work"
sha256sum --quiet -c inputs.sha256
project="$work/project"
runtime=$(python3 - "$project" <<'PY'
import json
from pathlib import Path
import sys

project = Path(sys.argv[1])
arena = json.loads((project / 'deploy/37.2-v1.3.json').read_bytes())['arena']
print(project / arena['runtime'])
PY
)

case "$mode" in
    train)
        if [[ "$execution" != baseline ]]; then
            grep -Eq '^[[:xdigit:]]{64} [ *]v13_performance\.py$' inputs.sha256
        fi
        exec 9>train.lock
        flock -n 9
        nvidia-smi --query-gpu=name,memory.total,mig.mode.current --format=csv,noheader
        deadline=$(date -d "$(squeue -h -j "${SLURM_JOB_ID:?}" -o '%e')" +%s)
        if [[ ! -s resume-entry.json ]]; then
            bash "$runtime/run.sh" "$runtime" "$work/train_v13.py" verify "$work"
        fi
        bash "$runtime/run.sh" "$runtime" "$work/train_v13.py" train "$work" --deadline "$deadline" --execution "$execution"
        ;;
    evaluate)
        digest=$(python3 -c 'import json; print(json.load(open("endpoint.json"))["policy_sha256"])')
        exec bash "$runtime/run.sh" "$runtime" "$work/evaluate_v13.py" "$project" \
            "$work/evaluation" "${SLURM_ARRAY_TASK_ID:?}" --policy "$work/final-policy.pt" --policy-sha256 "$digest"
        ;;
    score)
        python3 "$work/score_v13.py" "$project" --candidate "$work/evaluation" > score.json.pending
        mv score.json.pending score.json
        cat score.json
        ;;
    *) exit 2 ;;
esac
