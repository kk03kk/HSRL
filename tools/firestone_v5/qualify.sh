#!/bin/bash
# Qualification only. This script never submits a training job.
set -euo pipefail
cd "$1"
bank=$2
cpu=$(sbatch --parsable --dependency=afterok:"$bank" --kill-on-invalid-dep=yes \
    -p normal -c 8 --mem=32G -t 00:25:00 -J hsrl-v5-smoke -o "$PWD/smoke-%j.log" compute.sh "$PWD" cpu)
paired=$(sbatch --parsable --dependency=afterok:"$bank" --kill-on-invalid-dep=yes \
    -p gpu --gres=gpu:h100-47:1 --array=0-7%4 -c 8 --mem=32G -t 00:25:00 \
    -J hsrl-v5-paired -o "$PWD/paired-%A-%a.log" compute.sh "$PWD" bank)
perf=$(sbatch --parsable --dependency=afterok:"$bank" --kill-on-invalid-dep=yes \
    -p gpu --gres=gpu:h100-96:1 -c 8 --mem=32G -t 00:25:00 \
    -J hsrl-v5-perf -o "$PWD/perf-%j.log" compute.sh "$PWD" benchmark)
field=$(sbatch --parsable --dependency=afterok:"$cpu:$paired:$perf" --kill-on-invalid-dep=yes \
    -p normal -c 4 --mem=12G -t 00:12:00 -J hsrl-v5-accept -o "$PWD/accept-%j.log" compute.sh "$PWD" field)
arm=$(python3 -c 'import json; print(json.load(open("plan.json"))["approved_plan_reward"])')
verify=$(sbatch --parsable --dependency=afterok:"$field" --kill-on-invalid-dep=yes \
    -p gpu --gres=gpu:h100-47:1 -c 8 --mem=48G -t 00:15:00 \
    -J hsrl-v5-restore -o "$PWD/restore-%j.log" compute.sh "$PWD" verify "$arm")
printf 'cpu %s\npaired %s\nperformance %s\nassessment %s\nverify %s\n' "$cpu" "$paired" "$perf" "$field" "$verify" | tee -a jobs.tsv
