#!/bin/bash
#SBATCH -p normal
#SBATCH -C xcni
#SBATCH -c 8
#SBATCH --mem=6G
#SBATCH -t 00:45:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
work=$PWD
project="$HOME/projects/HSRL"
sha256sum --quiet -c evaluation-inputs.sha256
runtime=$(python3 -c 'import json; print(json.load(open("release.json"))["arena"]["runtime"])')
runtime="$project/$runtime"
py() { bash "$runtime/run.sh" "$runtime" "$@"; }
digest=$(python3 - <<'PY'
import json
from pathlib import Path
def read(name):
    return json.loads(Path(name).read_bytes())
entry = read("resume-entry.json")
spec = read("37.2-v3-exploration.json")
end = read("endpoint.json")
origin = entry["iteration"]
assert origin == spec["parent_iteration"] == 8941
assert origin <= end["from_iteration"] < end["iteration"]
assert end["config"] == entry["configuration"]
assert end["next_game_seed"] == int(spec["next_game_seed"]) + (end["iteration"] - origin) * spec["games"]
print(end["policy_sha256"])
PY
)
echo "$digest  final-policy.pt" | sha256sum --quiet -c -
case "${1:?evaluate or score}" in
 evaluate)
    lane=${SLURM_ARRAY_TASK_ID:?}
    for ((i=lane; i<100; i+=8)); do
        py "$work/evaluate_v3.py" --project "$project" --policy "$work/final-policy.pt" --index "$i" --output "$work/candidate" --capture-boards
    done
    ;;
 score)
    py "$work/score_v3_exploration.py" --project "$project" --baseline "$work/baseline-boards" --candidate "$work/candidate" --policy-sha256 "$digest" --output "$work/paired-results.json"
    ;;
 *) exit 2 ;;
esac
