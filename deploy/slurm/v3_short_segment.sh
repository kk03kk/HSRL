#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:h100-96:1
#SBATCH --exclude=xgpi0
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec 9>campaign.lock
flock -n 9
sha256sum --quiet -c short-window.sha256
sha256sum --quiet -c campaign.sha256
stage=${1:?stage required}
[[ $stage =~ ^[123]$ ]]
(cd "seg$stage" && sha256sum --quiet -c inputs.sha256)
deadline=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o '%e')" +%s)
runtime="$HOME/projects/HSRL/artifacts/audits/37.2-action-rules-150-RwprjuQ9"
bash "$runtime/run.sh" "$runtime" "$PWD/v3_short_segment.py" "$PWD" "$stage" "$deadline"
