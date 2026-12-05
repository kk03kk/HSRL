#!/bin/bash
#SBATCH --exclude=xgpi0,xgpi11
set -euo pipefail

mode=${1:?verify, train, evaluate or score}
work=$(realpath "${2:?Frozen V2.0 run directory}")
cd "$work"
sha256sum --quiet -c inputs.sha256
project="$work/project"
release="$project/deploy/37.2-v2.0.json"
runtime=$(python3 - "$project" "$release" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import sys

project, release = map(Path, sys.argv[1:])
arena = json.loads(release.read_bytes())["arena"]
runtime = project / arena["runtime"]
with (runtime / "run.sh").open("rb") as stream:
    assert file_digest(stream, "sha256").hexdigest() == arena["launcher_sha256"]
print(runtime)
PY
)

run() {
    bash "$runtime/run.sh" "$runtime" "$@"
}

verify() {
    if [[ ! -s resume-entry.json ]]; then
        run "$work/train_v13.py" verify "$work" --release "$release"
    fi
    if [[ ! -s preflight-head-graph.json ]]; then
        run "$work/verify_curve_training.py" "$work" --release "$release" \
            --execution core-head-graph --receipt preflight-head-graph.json
    fi
}

case "$mode" in
    verify|train)
        exec 9>train.lock
        flock -n 9
        nvidia-smi --query-gpu=name,memory.total,mig.mode.current --format=csv,noheader
        verify
        if [[ "$mode" == train ]]; then
            deadline=$(date -d "$(squeue -h -j "${SLURM_JOB_ID:?}" -o '%e')" +%s)
            run "$work/train_v13.py" train "$work" --release "$release" --deadline "$deadline" --execution core-head-graph
        fi
        ;;
    evaluate)
        digest=$(python3 - <<'PY'
from hashlib import file_digest
import json
from pathlib import Path

endpoint = json.loads(Path("endpoint.json").read_bytes())
assert endpoint["execution"]["mode"] == "core-head-graph"
with open("training/latest.pt", "rb") as stream:
    assert file_digest(stream, "sha256").hexdigest() == endpoint["checkpoint_sha256"]
print(endpoint["policy_sha256"])
PY
)
        run "$work/evaluate_v13.py" "$project" "$work/evaluation" "${SLURM_ARRAY_TASK_ID:?}" --release "$release" --capture-champions --policy "$work/final-policy.pt" --policy-sha256 "$digest"
        ;;
    score)
        python3 "$work/score_v20.py" "$work"
        ;;
    *) exit 2 ;;
esac
