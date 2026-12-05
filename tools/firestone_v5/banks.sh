#!/bin/bash
set -euo pipefail
cd "$1"
splits=(train holdout)
split=${splits[SLURM_ARRAY_TASK_ID]}
source_dir="$PWD/../37.2-firestone-v4-prep-20261203/banks"
build="banks/$split-$SLURM_JOB_ID"
mkdir "$build"
cargo/release/examples/extend_warbands "$source_dir/$split.jsonl" "$build/bank.jsonl" "$build/extension.jsonl" "$SLURM_CPUS_PER_TASK"
python3 bank_receipt.py "$split" "$build" "$source_dir"
