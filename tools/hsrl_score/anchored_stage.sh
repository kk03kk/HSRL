#!/bin/bash
#SBATCH --exclude=xgpi0
set -euo pipefail
cd "${1:?stage directory}"
phase=${2:?phase}
work=$PWD
root=$(realpath ..)
audits=$(realpath ../..)
v6="$audits/37.2-firestone-v6-20261203"
armor="$audits/37.2-armor-teaching-20261204"
champion="$audits/37.2-hsrl-t20-focal-3h-20261203"
protocol="$work/37.2-hsrl-score.json"
sha256sum --quiet -c inputs.sha256

gate() {
    bash "$v6/run.sh" "$v6" "$work/anchored_gate.py" "$protocol" "$v6" \
        "$root/donors/late/dev-seeds.json" "$audits/37.2-t20-teaching-report-20261203/cases" \
        "$armor/states-1.jsonl.gz" "$@"
    python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["accepted"] else 2)' "${@: -1}"
}

case "$phase" in
    pre)
        parent=$(python3 -c 'import json; print(json.load(open("experiment.json"))["parent"])')
        bash "$v6/run.sh" "$v6" "$work/anchored_checkpoint.py" "$parent" "$work/experiment.json" "$work/start-policy.pt"
        gate "$parent" "$work/start-policy.pt" "$work/pre-gate.json"
        ;;
    train)
        exec 9>train.lock
        flock -n 9
        nvidia-smi --query-gpu=name,memory.total,mig.mode.current --format=csv,noheader
        python3 -c 'import json; assert json.load(open("pre-gate.json"))["accepted"]'
        common=("$protocol" "$v6" "$work/training" --temperature 2.0 --training-runtime "$work" \
                --legacy-parity "$work/legacy-parity.json" --experiment "$work/experiment.json")
        bash "$v6/run.sh" "$work" "$work/train.py" verify-resume "${common[@]}"
        limit=$(squeue -h -j "${SLURM_JOB_ID:?}" -o '%e')
        bash "$v6/run.sh" "$work" "$work/train.py" resume "${common[@]}" --replace-turn-limit --economy-audit \
             --deadline-unix-seconds "$(date -d "$limit" +%s)" --stop-after 10000
        sha256sum "$work/training/latest.pt" > endpoint.sha256.partial
        mv endpoint.sha256.partial endpoint.sha256
        ;;
    post)
        sha256sum --quiet -c endpoint.sha256
        bash "$v6/run.sh" "$v6" "$work/anchored_checkpoint.py" "$work/training/latest.pt" "$work/experiment.json" "$work/final-policy.pt"
        sha256sum "$work/final-policy.pt" > policy.sha256.partial
        mv policy.sha256.partial policy.sha256
        gate "$champion/training/latest.pt" "$work/final-policy.pt" "$work/post-gate.json"
        ;;
    evaluate)
        sha256sum --quiet -c policy.sha256
        digest=$(cut -d' ' -f1 policy.sha256)
        bash "$v6/run.sh" "$v6" "$work/evaluate.py" "$protocol" "$v6" "$work/final-policy.pt" "$digest" \
            "$work/heldout" "${SLURM_ARRAY_TASK_ID:?}" --anchored-policy
        ;;
    score)
        sha256sum --quiet -c policy.sha256
        candidate=$(cut -d' ' -f1 policy.sha256)
        incumbent=$(cut -d' ' -f1 "$champion/endpoint.sha256")
        bash "$v6/run.sh" "$v6" "$work/score.py" "$protocol" "$v6" "$work/score.json" \
            --candidate "$work/heldout" --checkpoint-sha256 "$candidate" \
            --incumbent "$champion/heldout" --incumbent-sha256 "$incumbent"
        ;;
    *) exit 2 ;;
esac
