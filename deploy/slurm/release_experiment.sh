#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath "${1:?Provide the release evaluation directory}")
mode=${2:?Provide the release experiment stage}
project="$HOME/projects/HSRL"
audits="$project/artifacts/audits"
bootstrap=$(realpath "${HSRL_RELEASE_BOOTSTRAP:?Provide the verified release bootstrap directory}")
historical="$audits/37.2-historical-v1-20261202"
python="$project/artifacts/warband/37.2-20261127/ppo-mainline-20261129-192/env/venv/bin/python"
native="$bootstrap/venv/lib/python3.12/site-packages"
export PYTHONPATH="$native:$audits/37.2-t1-seven-warband-v1:$audits/37.2-launch-readiness-20261201"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cd "$root"
sha256sum --quiet -c release-code.sha256
sha256sum --quiet -c experiment-code.sha256
(cd "$bootstrap" && sha256sum --quiet -c wheels.sha256)

case "$mode" in
    training-assets)
        exec "$python" -u release_experiment.py "$root" "$historical" "$mode"
        ;;
    warband)
        cohort=${3:?Provide the cohort}
        label=${4:-}
        if [[ -z "$label" ]]; then
            labels=(BC 2713 3001 A24 B24 B120 B216 B312)
            label=${labels[${SLURM_ARRAY_TASK_ID:?Provide a model label or submit an array}]}
        fi
        sha256sum --quiet -c banks.sha256
        exec "$python" -u release_experiment.py "$root" "$historical" "$mode" "$cohort" "$label"
        ;;
    summary)
        exec "$python" -u release_experiment.py "$root" "$historical" "$mode" "${3:?Provide the cohort}"
        ;;
    train)
        through=${3:?Provide the final iteration of this segment}
        sha256sum --quiet -c banks.sha256
        end=$(sed -n 's/^commit=//p' "$bootstrap/build.txt")
        test "$end" = "$(cat source-commit.txt)"
        engine=$("$python" -c 'import json; print(json.load(open("qualification.json"))["engine"])')
        parent=$("$python" -c 'import json; print(json.load(open("ppo-inputs/assets.json"))["models"]["B312"]["sha256"])')
        exec 9>train.lock
        flock -n 9
        flags=()
        if [[ -f "$root/training/latest.pt" ]]; then flags+=(--resume); fi
        exec "$python" -um taverngym.ppo_train train --out "$root/training" \
            --init "$root/ppo-inputs/BC.pt" --admission "$root/ppo-inputs/admission.json" \
            --parent "$root/ppo-inputs/B312.pt" --parent-sha256 "$parent" --parent-engine "$engine" \
            --code-commit "$end" --arena-plan "$root/ppo-inputs/arena.json" \
            --first-seed 3722587410180000000 --seed 2026120201 --games 256 --concurrent 256 --workers 8 \
            --iterations 96 --stop-after "$through" --snapshot-every 1 --precision bf16 --temperature 1.12 \
            --entropy-coef .002 --bc-kl-scale 0 --minibatch 2048 --microbatch 512 --policy-batch-size 256 \
            --resident-rollout --continuation-lr 7.5e-6 --target-kl .02 --rollback-kl .05 "${flags[@]}"
        ;;
    *) exit 2 ;;
esac
