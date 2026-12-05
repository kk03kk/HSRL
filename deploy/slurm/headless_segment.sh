#!/bin/bash
#SBATCH --exclude=xgpi0,xgpi11
set -euo pipefail

mode=${1:?preflight, benchmark, train, evaluate or score}
work=$(realpath "${2:?Frozen run directory}")
cd "$work"
sha256sum --quiet -c inputs.sha256
release="$work/project/deploy/37.2-headless.json"
runtime=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["arena"]["runtime"])' "$release")
run() { bash "$runtime/run.sh" "$runtime" "$@"; }

if [[ "$mode" == score ]]; then
    exec python3 "$work/score_headless_segment.py" "$work"
fi
nvidia-smi --query-gpu=name,memory.total,mig.mode.current --format=csv,noheader
if [[ "$mode" != evaluate ]]; then
    exec 9>"$work/training.lock"
    flock -n 9
fi

case "$mode" in
    preflight)
        mode_name=${3:-core-graph}
        if [[ ! -s resume-entry.json ]]; then
            run "$work/train_v13.py" verify "$work" --release "$release"
        fi
        run "$work/verify_curve_training.py" "$work" --release "$release" \
            --execution "$mode_name" --receipt "preflight-$mode_name.json"
        ;;
    benchmark)
        mode_name=${3:?Execution mode}
        out=${4:-"$work/benchmark-$mode_name.json"}
        rounds=${5:-3}
        nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm \
            --format=csv,noheader,nounits -lms 250 > "$out.gpu.csv" 9>&- &
        monitor=$!
        trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
        run "$work/benchmark_headless_ppo.py" "$work" "$release" "$out" "$mode_name" --rounds "$rounds"
        ;;
    train)
        sha256sum --quiet -c admission.sha256
        execution=$(python3 -c 'import json; print(json.load(open("admission.json"))["execution"])')
        deadline=$(date -d "$(squeue -h -j "${SLURM_JOB_ID:?}" -o '%e')" +%s)
        run "$work/train_v13.py" train "$work" --release "$release" \
            --deadline "$deadline" --execution "$execution"
        ;;
    evaluate)
        digest=$(python3 - "$work" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import sys

work = Path(sys.argv[1])
endpoint = json.loads((work / "endpoint.json").read_bytes())
assert endpoint["config"]["branch"]["policy_mode"] == "main-model-only"
with (work / "training/latest.pt").open("rb") as stream:
    assert file_digest(stream, "sha256").hexdigest() == endpoint["checkpoint_sha256"]
print(endpoint["policy_sha256"])
PY
)
        run "$work/evaluate_v13.py" "$work/project" "$work/evaluation" "${SLURM_ARRAY_TASK_ID:?}" \
            --release "$release" --capture-champions --main-model-only \
            --policy "$work/final-policy.pt" --policy-sha256 "$digest"
        ;;
    *)
        exit 2
        ;;
esac
