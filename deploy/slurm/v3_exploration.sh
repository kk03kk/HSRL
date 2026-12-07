#!/bin/bash
#SBATCH -p gpu-long
#SBATCH --exclude=xgpi0
#SBATCH --gres=gpu:h100-96:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:05:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
work=$PWD
exec 9>run.lock
flock -n 9
sha256sum --quiet -c inputs.sha256
runtime=$(python3 -c 'import json; print(json.load(open("release.json"))["arena"]["runtime"])')
runtime="$HOME/projects/HSRL/$runtime"
py() { bash "$runtime/run.sh" "$runtime" "$@"; }
case "${1:?preflight or train}" in
 preflight)
    test ! -e endpoint.json
    sha256sum --quiet -c admission.sha256
    py "$work/verify_curve_training.py" "$work" --release "$work/release.json" --execution v3-throughput --receipt "verify-$SLURM_JOB_ID.json"
    py "$work/benchmark_headless_ppo.py" "$work" "$work/release.json" "$work/bench-$SLURM_JOB_ID.json" v3-throughput --rounds 4 --checkpoint-io
    ;;
 train)
    sha256sum --quiet -c admission.sha256
    test ! -e endpoint.json
    deadline=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o '%e')" +%s)
    py "$work/train_v13.py" train "$work" --release "$work/release.json" --execution v3-throughput --deadline "$deadline"
    ;;
 *) exit 2 ;;
esac
