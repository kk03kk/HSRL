#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:h100-96:1
#SBATCH --exclude=xgpi0
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec 9>training.lock
flock -n 9
sha256sum --quiet -c inputs.sha256
sha256sum --quiet -c continuation.sha256
test ! -e endpoint.json
if compgen -G 'training/iteration-*.json' >/dev/null; then
    echo 'A partial segment already exists. Check its saved time and endpoint.' >&2
    exit 1
fi
sha256sum --quiet -c start.sha256
deadline=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o '%e')" +%s)
runtime=$(python3 -c 'import json; print(json.load(open("release.json"))["arena"]["runtime"])')
runtime="$HOME/projects/HSRL/$runtime"
bash "$runtime/run.sh" "$runtime" "$PWD/train_v13.py" train "$PWD" \
    --release "$PWD/release.json" --execution v3-throughput --deadline "$deadline"
python3 - <<'PY'
import hashlib
import json
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_bytes())

end = read("endpoint.json")
start = read("continuation.json")
assert end["from_iteration"] == start["iteration"] < end["iteration"]
assert end["config"] == read("resume-entry.json")["configuration"]
assert end["next_game_seed"] == int(start["next_game_seed"]) + (end["iteration"] - start["iteration"]) * end["config"]["games"]
for name, key in [("training/latest.pt", "checkpoint_sha256"), ("final-policy.pt", "policy_sha256")]:
    with open(name, "rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == end[key]
PY
