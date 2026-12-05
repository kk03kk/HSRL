#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath "${1:?Provide the release evaluation directory}")
cd "$root"
label=$(python3 - "${SLURM_ARRAY_TASK_ID:?Submit the three confirmation requests as an array}" <<'PY'
import json
import sys

with open('selection/summary.json', encoding='utf-8') as stream:
    summary = json.load(stream)
assert summary['cohort'] == 'selection'
labels = tuple(dict.fromkeys((*summary['ranking'][:2], 'B24')))
index = int(sys.argv[1])
if index < len(labels):
    print(labels[index])
PY
)
if [[ -z "$label" ]]; then exit 0; fi
exec bash release_policy_pair.sh "$root" confirmation "$label"
