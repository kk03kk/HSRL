#!/bin/bash
#SBATCH --job-name=hsrl-v13-eval
#SBATCH --exclude=xgpi0,xgpi11
set -euo pipefail

project="$HOME/projects/HSRL"
output=$(realpath -m "${1:?Specify an evaluation output directory}")
shift
runtime=$(python3 - "$project" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

project = Path(sys.argv[1])
release = json.loads((project / 'deploy/37.2-v1.3.json').read_bytes())
arena = release['arena']
runtime = project / arena['runtime']
assert hashlib.sha256((runtime / 'run.sh').read_bytes()).hexdigest() == arena['launcher_sha256']
print(runtime)
PY
)
exec bash "$runtime/run.sh" "$runtime" "$project/tools/high_pressure/evaluate_v13.py" \
    "$project" "$output" "${SLURM_ARRAY_TASK_ID:?Use a Slurm array index 0–3}" "$@"
