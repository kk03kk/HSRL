#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-96:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --exclude=xgpi0
set -euo pipefail
work=$(realpath "$1")
stage=$2
v6=$(realpath "$work/../37.2-firestone-v6-20261203")
protocol="$work/37.2-hsrl-score.json"
parity="$work/legacy-parity.json"
output="$work/training"
cd "$work"
sha256sum --quiet -c inputs.sha256

if [[ "$stage" == train ]]; then
    exec 9>"$work/train.lock"
    flock -n 9
    nvidia-smi --query-gpu=name,memory.total,mig.mode.current --format=csv,noheader
    seconds=${3:-10800}
    [[ "$seconds" =~ ^[1-9][0-9]*$ ]]
    common=("$protocol" "$v6" "$output" --temperature 2.0 --training-runtime "$work")
    if [[ ! -f "$output/preflight.json" ]]; then
        bash "$v6/run.sh" "$work" "$work/train.py" prepare "${common[@]}"
    fi
    bash "$v6/run.sh" "$work" "$work/train.py" verify-resume "${common[@]}" --legacy-parity "$parity"
    deadline=()
    if [[ -n ${SLURM_JOB_ID:-} ]]; then
        job_end=$(squeue -h -j "$SLURM_JOB_ID" -o '%e')
        [[ -n "$job_end" ]]
        deadline=(--deadline-unix-seconds "$(date -d "$job_end" +%s)")
    fi
    echo "Requested PPO time budget: $seconds seconds"
    bash "$v6/run.sh" "$work" "$work/train.py" resume "${common[@]}" --legacy-parity "$parity" \
        --replace-turn-limit --economy-audit --seconds "$seconds" "${deadline[@]}" --stop-after 10000
    sha256sum "$output/latest.pt" > "$work/endpoint.sha256.partial"
    mv "$work/endpoint.sha256.partial" "$work/endpoint.sha256"
elif [[ "$stage" == evaluate ]]; then
    sha256sum --quiet -c "$work/endpoint.sha256"
    digest=$(cut -d' ' -f1 "$work/endpoint.sha256")
    bash "$v6/run.sh" "$v6" "$work/evaluate.py" "$protocol" "$v6" "$output/latest.pt" "$digest" \
        "$work/heldout" "${SLURM_ARRAY_TASK_ID:?}"
elif [[ "$stage" == score ]]; then
    sha256sum --quiet -c "$work/endpoint.sha256"
    digest=$(cut -d' ' -f1 "$work/endpoint.sha256")
    bash "$v6/run.sh" "$v6" "$work/score.py" "$protocol" "$v6" "$work/score.json" \
        --candidate "$work/heldout" --checkpoint-sha256 "$digest"
elif [[ "$stage" == diagnose ]]; then
    sha256sum --quiet -c "$work/endpoint.sha256"
    bash "$v6/run.sh" "$work" "$work/temperature_diagnostics.py" "$work" "$work/diagnostics.json" \
        "$work/../37.2-hsrl-score-20261203"
elif [[ "$stage" == report ]]; then
    bash "$v6/run.sh" "$v6" "$work/temperature_report.py" "$work"
else
    exit 2
fi
