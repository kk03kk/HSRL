#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
exec 9>training.lock
flock -n 9
test ! -e training && test ! -e endpoint.json && test ! -e resume-entry.json || exit 2
sha256sum --quiet -c frozen.sha256
rt="$V/build/candidate/runtime"
mode=$(cat mode)
case "$mode" in
    smoke) ;;
    first) (cd "$(cat smoke)" && sha256sum --quiet -c verified.sha256) ;;
    later) (cd "$(cat parent)" && sha256sum --quiet -c verified.sha256) ;;
    *) exit 2 ;;
esac
bash "$rt/run.sh" "$rt" "$PWD/bind_segment.py"
sha256sum --quiet -c static.sha256 inputs.sha256
bash "$rt/run.sh" "$rt" "$PWD/train_v13.py" verify "$PWD" --release "$PWD/release.json"
bash "$rt/run.sh" "$rt" "$PWD/probe.py"
sha256sum --quiet -c continuation.sha256 start.sha256
deadline=$(( $(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o '%e')" +%s) - 120 ))
if [[ "$mode" == smoke ]]; then
    # The trainer restores state before its loop and reserves 180s to save.
    # Allow a cold start, while keeping the scheduler's earlier cutoff.
    smoke_end=$(( $(date +%s) + 600 ))
    if (( smoke_end < deadline )); then deadline=$smoke_end; fi
fi
bash "$rt/run.sh" "$rt" "$PWD/train_v13.py" train "$PWD" --release "$PWD/release.json" --execution v3-throughput --deadline "$deadline"
bash "$rt/run.sh" "$rt" "$PWD/check_ten.py"
sha256sum --quiet -c frozen.sha256 static.sha256 inputs.sha256 continuation.sha256
bash "$rt/run.sh" "$rt" "$PWD/verify.py" |tee verify.log
sha256sum --quiet -c verified.sha256
