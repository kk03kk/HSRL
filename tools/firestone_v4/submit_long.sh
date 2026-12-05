#!/bin/bash
set -euo pipefail
root=$1
mode=$2
cd "$root"
arm=$(python3 -c 'import json,pathlib,sys;p=json.load(open("preflight.json"));assert p["ready"] and p["selected"] in ("A","B") and pathlib.Path(p["checkpoint"]).is_file();print(p["selected"])')
if [[ "$mode" == --check ]]; then
  printf 'Ready to resume the qualified arm %s. No long-training jobs submitted.\n' "$arm"
  exit 0
fi
if [[ "$mode" != --launch-approved ]]; then
  printf 'Pass --launch-approved only after explicit approval.\n' >&2
  exit 2
fi
exec 9>"long-submission.lock"
flock -n 9
if [[ -s long-jobs.tsv ]]; then
  printf 'Existing long-training submissions are recorded in long-jobs.tsv.\n' >&2
  exit 2
fi
previous=
for stage in 1 2 3; do
  deps=()
  if [[ -n "$previous" ]]; then
    deps=(--dependency="afterok:$previous" --kill-on-invalid-dep=yes)
  fi
  job=$(sbatch --parsable -p gpu --gres=gpu:h100-96:1 --exclude=xgpi0 -c 8 --mem=48G -t 03:00:00 \
      -J "hsrl-v4-long-$stage" -o "long-$stage-%j.log" "${deps[@]}" train.sh "$root" "$arm" segment --launch-approved)
  previous=${job%%;*}
  printf '%s\t%s\t%s\n' "$stage" "$arm" "$previous" | tee -a long-jobs.tsv
done
