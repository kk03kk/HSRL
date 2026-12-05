#!/bin/bash
#SBATCH --exclude=xgpi0,xgpi11
set -euo pipefail

mode=${1:?train, evaluate or score}
work=$(realpath "${2:?Frozen run directory}")
cd "$work"
sha256sum --quiet -c inputs.sha256
project="$work/project"
release="$project/deploy/37.2-v1.4.json"
readarray -t paths < <(python3 - "$project" "$release" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

project, release = map(Path, sys.argv[1:])
spec = json.loads(release.read_bytes())
arena = spec['arena']
runtime = project / arena['runtime']
assert sha256((runtime / 'run.sh').read_bytes()).hexdigest() == arena['launcher_sha256']
print(runtime)
baseline = spec['evaluation'].get('continuation_baseline')
if baseline:
    results = project / baseline['results']
    assert sha256(results.read_bytes()).hexdigest() == baseline['results_sha256']
    print(project / baseline['directory'])
    print(results)
else:
    print(runtime / 'evaluation')
    print(runtime / 'results.json')
PY
)
runtime=${paths[0]:?Missing verified runtime}

case "$mode" in
    train)
        exec 9>train.lock
        flock -n 9
        nvidia-smi --query-gpu=name,memory.total,mig.mode.current --format=csv,noheader
        deadline=$(date -d "$(squeue -h -j "${SLURM_JOB_ID:?}" -o '%e')" +%s)
        if [[ ! -s resume-entry.json ]]; then
            bash "$runtime/run.sh" "$runtime" "$work/train_v13.py" verify "$work" --release "$release"
        fi
        if [[ ! -s preflight.json ]]; then
            bash "$runtime/run.sh" "$runtime" "$work/verify_curve_training.py" "$work" \
                --release "$release" --single-execution
        fi
        exec bash "$runtime/run.sh" "$runtime" "$work/train_v13.py" train "$work" \
            --release "$release" --deadline "$deadline" --execution core-graph
        ;;
    evaluate)
        readarray -t args < <(python3 - <<'PY'
from pathlib import Path
from hashlib import file_digest
import json
d = json.loads(Path('endpoint.json').read_bytes())
assert d['execution']['mode'] == 'core-graph'
with open('training/latest.pt', 'rb') as f:
    assert file_digest(f, 'sha256').hexdigest() == d['checkpoint_sha256']
print(d['policy_sha256'])
PY
)
        digest=${args[0]:?Missing verified policy digest}
        nvidia-smi --query-gpu=name,memory.total,mig.mode.current --format=csv,noheader
        exec bash "$runtime/run.sh" "$runtime" "$work/evaluate_v13.py" "$project" \
            "$work/evaluation" "${SLURM_ARRAY_TASK_ID:?}" --release "$release" --capture-champions \
            --policy "$work/final-policy.pt" --policy-sha256 "$digest"
        ;;
    score)
        exec python3 "$work/report-code/high_pressure/report_curve_champions.py" "$release" \
            "$runtime/eval-seeds.json" "$work/evaluation" "${paths[1]:?Missing baseline evaluation}" "${paths[2]:?Missing baseline results}" \
            "$runtime/source/crates/taverngym/data/cards-37.2.json" "$work/route-labels.json" \
            "$work" --endpoint "$work/endpoint.json"
        ;;
    *) exit 2 ;;
esac
