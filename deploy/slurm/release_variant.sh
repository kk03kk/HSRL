#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath "${1:?Provide the release evaluation directory}")
mode=${2:?Provide the checkpoint qualification or evaluation stage}
project="$HOME/projects/HSRL"
audits="$project/artifacts/audits"
bootstrap=$(realpath "${HSRL_RELEASE_BOOTSTRAP:?Provide the verified release bootstrap directory}")
python="$project/artifacts/warband/37.2-20261127/ppo-mainline-20261129-192/env/venv/bin/python"
native="$bootstrap/venv/lib/python3.12/site-packages"
export PYTHONPATH="$native:$audits/37.2-strength-v1-20261201:$audits/37.2-t1-seven-warband-v1:$audits/37.2-launch-readiness-20261201"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cd "$root"
sha256sum --quiet -c release-code.sha256 -c experiment-code.sha256 -c variant-code.sha256
(cd "$bootstrap" && sha256sum --quiet -c wheels.sha256)
if [[ "$mode" == score ]]; then sha256sum --quiet -c banks.sha256; fi
exec "$python" -u release_variant.py "$root" "$mode"
