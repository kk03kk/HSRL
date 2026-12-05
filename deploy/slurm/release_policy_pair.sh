#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath "${1:?Provide the release evaluation directory}")
cohort=${2:?Provide the cohort}
label=${3:-}
if [[ -z "$label" ]]; then
    labels=(BC 2713 3001 A24 B24 B120 B216 B312)
    label=${labels[${SLURM_ARRAY_TASK_ID:?Provide a model label or submit an array}]}
fi
cd "$root"
bash release_policy.sh "$root" score "$cohort" mirror "$label"
bash release_experiment.sh "$root" warband "$cohort" "$label"
