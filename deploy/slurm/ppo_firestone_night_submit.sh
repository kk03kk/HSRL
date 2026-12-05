#!/bin/bash
set -euo pipefail
cd "$1"
exec 8>submission.lock
flock -n 8
smoke=$(cat smoke.job)
manifest=$(cat manifest.job)
test -s smoke/stage-1.json
test -s smoke/stage-2.json
test -s seeds.json
for id in "$smoke" "$manifest"; do
    sacct -X -n -P -j "$id" -o State,ExitCode | grep -qx 'COMPLETED|0:0'
done
if ! grep -q '  seeds.json$' evaluation-inputs.sha256; then
    sha256sum seeds.json >> evaluation-inputs.sha256
fi
sha256sum --quiet -c training-inputs.sha256
sha256sum --quiet -c evaluation-inputs.sha256
touch jobs.tsv

submit_once() {
    local name=$1 existing id
    shift
    existing=$(awk -v name="$name" '$1 == name && NF == 2 {print $2}' jobs.tsv)
    if [[ -n "$existing" ]]; then
        printf '%s\n' "$existing"
        return
    fi
    if ! id=$(sbatch --parsable "$@"); then
        return 1
    fi
    [[ "$id" =~ ^[0-9]+$ ]] || return 1
    printf '%s\t%s\n' "$name" "$id" >> jobs.tsv
    printf '%s\n' "$id"
}

full=(-p gpu --gres=gpu:h100-96:1 --exclude=xgpi0 --no-requeue -c 8 --mem=48G -t 02:59:00)
mig=(-p gpu --gres=gpu:h100-47:1 -c 8 --mem=28G -t 00:12:00 --array=0-3%2)
dep=(--kill-on-invalid-dep=yes)
one=$(submit_once stage1 "${full[@]}" "${dep[@]}" --dependency="afterok:$smoke:$manifest" \
    -J hsrl-fs-stage1 -o "$PWD/stage1-%j.log" ppo_firestone_night.sh "$PWD" 1)
two=$(submit_once stage2 "${full[@]}" "${dep[@]}" --dependency="afterok:$one" \
    -J hsrl-fs-stage2 -o "$PWD/stage2-%j.log" ppo_firestone_night.sh "$PWD" 2)
three=$(submit_once stage3 "${full[@]}" "${dep[@]}" --dependency="afterok:$two" \
    -J hsrl-fs-stage3 -o "$PWD/stage3-%j.log" ppo_firestone_night.sh "$PWD" 3)
base=$(submit_once eval-v1 "${mig[@]}" "${dep[@]}" --dependency="afterok:$manifest" \
    -J hsrl-fs-v1-eval -o "$PWD/baseline-%A-%a.log" ppo_firestone_night_eval_grouped.sh "$PWD" baseline)
parent=$(submit_once eval-243 "${mig[@]}" "${dep[@]}" --dependency="afterok:$manifest" \
    -J hsrl-fs-243-eval -o "$PWD/parent-%A-%a.log" ppo_firestone_night_eval_grouped.sh "$PWD" parent)
final=$(submit_once eval-final "${mig[@]}" "${dep[@]}" --dependency="afterok:$three:$manifest" \
    -J hsrl-fs-final-eval -o "$PWD/candidate-%A-%a.log" ppo_firestone_night_eval_grouped.sh "$PWD" candidate)
submit_once report -p normal -c 4 --mem=12G -t 00:12:00 "${dep[@]}" --dependency="afterok:$base:$parent:$final" \
    -J hsrl-fs-summary -o "$PWD/report-%j.log" evaluate.sh "$PWD" report >/dev/null
awk 'NF == 2' jobs.tsv
