#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-96:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --exclude=xgpi0
set -euo pipefail
cd "${1:?stage directory}"
stage=${2:?phase}
work=$PWD
audits=$(realpath ../..)
v6="$audits/37.2-firestone-v6-20261203"
champion="$audits/37.2-hsrl-t20-focal-3h-20261203"
protocol="$work/37.2-hsrl-score.json"
output="$work/training"
sha256sum --quiet -c inputs.sha256

case "$stage" in
    train)
        exec 9>train.lock
        flock -n 9
        nvidia-smi --query-gpu=name,memory.total,mig.mode.current --format=csv,noheader
        common=("$protocol" "$v6" "$output" --temperature 2.0 --training-runtime "$work" \
                --legacy-parity "$work/legacy-parity.json" --experiment "$work/experiment.json")
        bash "$v6/run.sh" "$work" "$work/train.py" verify-resume "${common[@]}"
        limit=$(squeue -h -j "${SLURM_JOB_ID:?}" -o '%e')
        bash "$v6/run.sh" "$work" "$work/train.py" resume "${common[@]}" --replace-turn-limit --economy-audit \
             --deadline-unix-seconds "$(date -d "$limit" +%s)" --stop-after 10000
        sha256sum "$output/latest.pt" > endpoint.sha256.partial
        mv endpoint.sha256.partial endpoint.sha256
        ;;
    evaluate)
        sha256sum --quiet -c endpoint.sha256
        digest=$(cut -d' ' -f1 endpoint.sha256)
        bash "$v6/run.sh" "$v6" "$work/evaluate.py" "$protocol" "$v6" "$output/latest.pt" "$digest" \
             "$work/heldout" "${SLURM_ARRAY_TASK_ID:?}"
        ;;
    score)
        sha256sum --quiet -c endpoint.sha256
        candidate=$(cut -d' ' -f1 endpoint.sha256)
        incumbent=$(cut -d' ' -f1 "$champion/endpoint.sha256")
        bash "$v6/run.sh" "$v6" "$work/score.py" "$protocol" "$v6" "$work/score.json" \
             --candidate "$work/heldout" --checkpoint-sha256 "$candidate" \
             --incumbent "$champion/heldout" --incumbent-sha256 "$incumbent"
        ;;
    *) exit 2 ;;
esac
