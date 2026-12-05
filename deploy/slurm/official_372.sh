#!/usr/bin/env bash
#SBATCH --job-name=hsrl-372
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=xgpi0
set -euo pipefail

mode=${1:-verify}
project="$HOME/projects/HSRL"
active="$project/deploy/37.2-active.json"
if [[ ! -s "$active" ]]; then
    echo "Missing the qualified 37.2 deployment pointer: $active" >&2
    exit 1
fi
mapfile -t selected < <(python3 - "$project" "$active" "$mode" <<'PY'
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

project, manifest = map(Path, sys.argv[1:3])
active = json.loads(manifest.read_bytes())
if (active.get("simulation_release") and sys.argv[3] in {"train", "evaluate"}
        and os.environ.get("HSRL_REPLAY_HISTORICAL") != "1"):
    raise SystemExit(f"Historical arena. Use {active['simulation_release']} for current work "
                     "or set HSRL_REPLAY_HISTORICAL=1 to reproduce the archived experiment.")
run = (project / active["audit"]).resolve()
audits = (project / "artifacts/audits").resolve()
parent = (project / active["historical_assets"]).resolve()
if run.parent != audits or parent.parent != audits:
    raise ValueError("Training and historical assets must belong to the registered audit directories")
payload = (run / "release/deployment.json").read_bytes()
decision = json.loads(payload)
if (hashlib.sha256(payload).hexdigest() != active["deployment_sha256"]
        or decision["model"] != active["model"] or decision["engine"] != active["engine"]):
    raise ValueError("Deployment differs from the active release")
entry = run / "source/deploy/slurm/public_observation.sh"
if hashlib.sha256(entry.read_bytes()).hexdigest() != active["entry_sha256"]:
    raise ValueError("Training source does not match the released entry point")
dev_source = (project / active["development_source"]).resolve()
dev_run = (project / active.get("development_audit",active["audit"])).resolve()
if sys.argv[3] == "evaluate":
    if dev_run.parent != audits or any((dev_run/key).resolve() != (run/key).resolve()
                                      for key in ("package", "training", "parents")):
        raise ValueError("Development evaluator points at a different model or native package")
    digest = hashlib.sha256((dev_run / "development-eval/banks/banks.sha256").read_bytes()).hexdigest()
    seeds = hashlib.sha256((dev_run / "development-eval/manifest.json").read_bytes()).hexdigest()
    if digest != active["development_banks_sha256"] or seeds != active["development_seeds_sha256"]:
        raise ValueError("Development donor bank or paired seeds differ from the registered receipt")
    if audits not in dev_source.parents:
        raise ValueError("Invalid development evaluator directory")
    revision = subprocess.check_output(["git","-C",str(dev_source),"rev-parse","HEAD"], text=True).strip()
    if revision != active["development_source_commit"]:
        raise ValueError("Development evaluator revision changed")
    subprocess.run(["git","-C",str(dev_source),"diff","--quiet","HEAD","--","tools","deploy/slurm"], check=True)
print(run)
print(decision["lineage"])
print(parent)
print(dev_source)
print(dev_run)
PY
)
[[ "${#selected[@]}" == 5 ]]
candidate=${selected[0]}
export HSRL_RELEASE_ROOT="${selected[2]}"
entry="$candidate/source/deploy/slurm/public_observation.sh"
bash "$entry" "$candidate" verify
case "$mode" in
    verify) exit 0 ;;
    train)
        target=${2:?Specify the segment end iteration}
        [[ "$target" =~ ^[1-9][0-9]*$ && "$target" -le 96 ]]
        exec bash "$entry" "$candidate" train "${selected[1]}" "$target"
        ;;
    evaluate)
        export HSRL_EVAL_SOURCE="${selected[3]}"
        exec bash "$HSRL_EVAL_SOURCE/deploy/slurm/public_observation.sh" "${selected[4]}" development \
            "${selected[1]}" "${2:?snapshot iteration}" "${3:?mirror or warband}"
        ;;
    *) echo "Usage: official_372.sh verify | train END_ITERATION | evaluate ITERATION mirror|warband" >&2; exit 2 ;;
esac
