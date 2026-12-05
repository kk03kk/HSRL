#!/bin/bash
#SBATCH --exclude=xgpi0,xgpi11
set -euo pipefail
campaign=$(realpath "$1")
mode=$2
shift 2
cd "$campaign"
sha256sum --quiet --check campaign-inputs.sha256
if [[ "$mode" == advance || "$mode" == arm ]]; then
    exec 9>"$campaign/campaign.lock"
    flock 9
    exec python3 "$campaign/v21_campaign.py" "$mode" "$campaign" "$@"
fi
runtime=$(python3 -c 'import json; print(json.load(open("v21.json"))["arena"]["runtime"])')
exec bash "$runtime/run.sh" "$runtime" "$campaign/v21_campaign.py" "$mode" "$campaign" "$@"
