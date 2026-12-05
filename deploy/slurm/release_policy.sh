#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath "${1:?Provide an isolated release evaluation directory}")
mode=${2:?Choose prepare or score}
project="$HOME/projects/HSRL"
audits="$project/artifacts/audits"
bootstrap=$(realpath "${HSRL_RELEASE_BOOTSTRAP:?Provide the verified release bootstrap directory}")
inputs="$audits/37.2-historical-v1-20261202"
python="$project/artifacts/warband/37.2-20261127/ppo-mainline-20261129-192/env/venv/bin/python"
native="$bootstrap/venv/lib/python3.12/site-packages"
strength="$audits/37.2-strength-v1-20261201"
donors="$audits/37.2-t1-seven-warband-v1"
study="$audits/37.2-launch-readiness-20261201"
export PYTHONPATH="$native:$strength:$donors:$study" PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cd "$root"
sha256sum --quiet -c release-code.sha256
(cd "$bootstrap" && sha256sum --quiet -c wheels.sha256)
(cd "$strength" && sha256sum --quiet -c scripts.sha256)

case "$mode" in
    prepare) exec "$python" -u release_policy.py prepare "$root" "$inputs" "$bootstrap" ;;
    score)
        cohort=${3:?Provide the cohort}
        panel=${4:?Provide the panel}
        label=${5:-}
        if [[ -z "$label" ]]; then
            labels=(BC 2713 3001 A24 B24 B120 B216 B312)
            label=${labels[${SLURM_ARRAY_TASK_ID:?Provide a model label or submit an array}]}
        fi
        exec "$python" -u release_policy.py score "$root" "$inputs" "$cohort" "$label" "$panel"
        ;;
    *) exit 2 ;;
esac
