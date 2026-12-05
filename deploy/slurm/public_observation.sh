#!/usr/bin/env bash
set -euo pipefail
entry_dir=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
eval_source=${HSRL_EVAL_SOURCE:-"$entry_dir/../.."}
if [[ ! -f "$eval_source/tools/evaluate_public_observation.py" ]]; then
    eval_source="$HOME/projects/HSRL"
fi
candidate=$(realpath "${1:?candidate directory}")
stage=${2:?migration or training stage}
release=${HSRL_RELEASE_ROOT:-"$HOME/projects/HSRL/artifacts/audits/37.2-gold-20261202.DH3z69"}
python="$HOME/projects/HSRL/artifacts/warband/37.2-20261127/ppo-mainline-20261129-192/env/venv/bin/python"
cd "$candidate"
strength="$HOME/projects/HSRL/artifacts/audits/37.2-strength-v1-20261201"
export PYTHONPATH="$candidate/package:$strength:$HOME/projects/HSRL/artifacts/audits/37.2-t1-seven-warband-v1:$HOME/projects/HSRL/artifacts/audits/37.2-launch-readiness-20261201"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
case "$stage" in
    migrate|carry|carry-banks)
        (cd "$release" && sha256sum --quiet -c banks.sha256 release-code.sha256 experiment-code.sha256)
        wheels=("$candidate"/wheels/*.whl)
        test "${#wheels[@]}" = 1
        sha256sum "${wheels[0]}" > "$candidate/wheel.sha256"
        git -C "$candidate/source" rev-parse HEAD > "$candidate/training-source.txt"
        "$python" -m zipfile -e "${wheels[0]}" "$candidate/package"
        if [[ "$stage" == carry-banks ]]; then
            "$python" -u "$candidate/source/tools/migrate_public_observation.py" "$3" "$candidate/parents" --carry-new-banks
        elif [[ "$stage" == carry ]]; then
            "$python" -u "$candidate/source/tools/migrate_public_observation.py" "${3:?previous run}" "$candidate/parents" --carry-forward
        else
            "$python" -u "$candidate/source/tools/migrate_public_observation.py" "$release" "$candidate/parents"
        fi
        ;;
    train)
        label=${3:?model lineage}
        case "$label" in
            B24) first=3722587411200000000 ;;
            B312-R2) first=3722587411300000000 ;;
            *) exit 2 ;;
        esac
        if [[ -f "$candidate/parents/reference.pt" ]]; then
            inherited=$("$python" -c 'import json;print(json.load(open("parents/migration.json"))["inherited_public_iterations"])')
            first=$((first + 200000000 + (inherited - 4) * 1000000))
        fi
        sha256sum --quiet -c "$candidate/wheel.sha256"
        (cd "$release" && sha256sum --quiet -c banks.sha256)
        (cd "$candidate" && sha256sum --quiet -c banks.sha256)
        parent=$("$python" -c 'import json,sys; print(json.load(open("parents/migration.json"))["models"][sys.argv[1]]["sha256"])' "$label")
        engine=$("$python" -c 'import taverngym; print(taverngym.build_info()["source_hash"])')
        out="$candidate/training/$label"
        mkdir -p "$out"
        exec 9>"$out/.lock"
        flock -n 9
        resume=()
        if [[ -f "$out/latest.pt" ]]; then resume+=(--resume); fi
        exec "$python" -um taverngym.ppo_train train --out "$out" --init "$candidate/parents/BC.pt" \
            --admission "$candidate/parents/admission.json" --parent "$candidate/parents/$label.pt" \
            --parent-sha256 "$parent" --parent-engine "$engine" --code-commit "$(cat "$candidate/training-source.txt")" \
            --arena-plan "$candidate/banks/arena.json" --first-seed "$first" --seed 2026120212 \
            --games 256 --concurrent 256 --workers 8 --iterations 96 --stop-after "${4:-4}" --snapshot-every 1 \
            --precision bf16 --temperature 1.12 --entropy-coef .002 --bc-kl-scale 0 --minibatch 2048 \
            --microbatch 512 --policy-batch-size 256 --resident-rollout --continuation-lr 7.5e-6 \
            --target-kl .02 --rollback-kl .05 "${resume[@]}"
        ;;
    export|verify)
        sha256sum --quiet -c "$candidate/wheel.sha256"
        (cd "$release" && sha256sum --quiet -c banks.sha256)
        (cd "$candidate" && sha256sum --quiet -c banks.sha256)
        exec "$python" -u "$candidate/source/tools/publish_public_observation.py" "$stage" "$candidate" "$release"
        ;;
    dev-manifest)
        (cd development-eval/banks && sha256sum --quiet -c banks.sha256)
        (cd "$strength" && sha256sum --quiet -c scripts.sha256)
        exec 9>development-eval/.manifest.lock
        flock 9
        if [[ ! -s development-eval/manifest.json ]]; then
            "$python" -u "$eval_source/tools/evaluate_public_observation.py" "$candidate" "$release" dev-manifest
        fi
        ;;
    development)
        label=${3:?model lineage}
        iteration=${4:?snapshot iteration}
        panel=${5:?mirror or warband}
        [[ "$label" == B24 || "$label" == B312-R2 ]]
        [[ "$iteration" =~ ^[1-9][0-9]*$ && "$iteration" -le 96 ]]
        [[ "$panel" == mirror || "$panel" == warband ]]
        evaluator="$eval_source/tools/evaluate_public_observation.py"
        (cd "$strength" && sha256sum --quiet -c scripts.sha256)
        if [[ "$panel" == warband ]]; then
            (cd development-eval/banks && sha256sum --quiet -c banks.sha256)
        fi
        test -s development-eval/manifest.json
        exec 9>"development-eval/.$label-$iteration-$panel.lock"
        flock -n 9
        exec "$python" -u "$evaluator" "$candidate" "$release" dev-assess "$label" "$panel" --iteration "$iteration"
        ;;
    manifest|assess|summary)
        sha256sum --quiet -c "$candidate/wheel.sha256"
        (cd "$strength" && sha256sum --quiet -c scripts.sha256)
        if [[ "$stage" == assess ]]; then (cd "$candidate" && sha256sum --quiet -c banks.sha256); fi
        exec "$python" -u "$candidate/source/tools/evaluate_public_observation.py" "$candidate" "$release" "$stage" "${@:3}"
        ;;
    *) exit 2 ;;
esac
