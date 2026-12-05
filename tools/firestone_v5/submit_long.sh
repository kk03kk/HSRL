#!/bin/bash
set -euo pipefail
cd "$1"
arm=$(python3 - <<'PY'
import hashlib
import json
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_bytes())

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

plan = read("plan.json")
preflight = read("preflight.json")
field = read("bank-assessment.json")
reward = read("reward-assessment.json")
bank = read("banks/train.json")
assert field["passed"] and preflight["ready"]
assert reward.get("field_training_gate") or (reward["basis"] == "analytical" and not reward["short_training_started"])
assert preflight["selected"] == reward["selected"] == plan["approved_plan_reward"]
assert preflight["iteration"] == 1880 and preflight["optimizer_updates_executed"] == 0
assert preflight["plan_sha256"] == sha("plan.json")
assert preflight["checkpoint_sha256"] == sha(preflight["checkpoint"])
assert preflight["independent_seed_manifest_sha256"] == sha("independent-seeds.json")
assert preflight["bank_sha256"] == bank["sha256"] == sha(bank["bank"])
wheel = read("wheel.json")
assert preflight["wheel_sha256"] == wheel["sha256"] == sha(wheel["wheel"])
print(preflight["selected"])
PY
)
case "$2" in
    --check) printf 'Verified v5, reward %s and round 1880. No job submitted.\n' "$arm"; exit 0 ;;
    --launch-approved) ;;
    *) exit 2 ;;
esac
exec 9>long-submission.lock
flock -n 9
test ! -s long-jobs.tsv
job=$(sbatch --parsable -p gpu --gres=gpu:h100-96:1 -c 8 --mem=48G -t 03:00:00 \
    -J hsrl-v5-long -o "$PWD/long-%j.log" compute.sh "$PWD" segment "$arm" --launch-approved)
printf '%s\t%s\n' "$arm" "${job%%;*}" | tee -a long-jobs.tsv
