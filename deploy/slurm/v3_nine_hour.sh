#!/bin/bash
#SBATCH -p gpu-long
#SBATCH --gres=gpu:h100-96:1
#SBATCH --exclude=xgpi0
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=09:20:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec 9>campaign.lock
flock -n 9
sha256sum --quiet -c campaign.sha256
runtime="$HOME/projects/HSRL/artifacts/audits/37.2-action-rules-150-RwprjuQ9"
deadline=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o '%e')" +%s)
bash "$runtime/run.sh" "$runtime" "$PWD/v3_nine_hour.py" "$PWD" --deadline "$deadline"
