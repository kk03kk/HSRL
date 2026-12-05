#!/bin/bash
set -euo pipefail
cd "${1:?development directory}"
sha256sum --quiet -c inputs.sha256
v6="$PWD/../37.2-firestone-v6-20261203"
checkpoint="$PWD/../37.2-hsrl-t20-focal-3h-20261203/training/latest.pt"
if [[ ${2:?phase} == manifest ]]; then
    exec bash "$v6/run.sh" "$v6" "$PWD/tools/high_pressure/panel.py" "$v6" "$PWD"
fi
nvidia-smi --query-gpu=name,memory.total,mig.mode.current --format=csv,noheader
exec bash "$v6/run.sh" "$v6" "$PWD/tools/high_pressure/panel.py" "$v6" "$PWD" \
    "$PWD/cards-37.2.json" "$checkpoint" "${SLURM_ARRAY_TASK_ID:?}"
