#!/bin/bash
# Run from the private experiment directory. Use one stable key per planned job.
set -euo pipefail
key=${1:?usage: submit_once.sh KEY [sbatch options] script [args]}
shift
[[ "$key" =~ ^[a-zA-Z0-9_-]+$ && $# -gt 0 ]] || exit 2
mkdir -p .jobs
exec 9>".jobs/$key.lock"
flock -n 9 || exit 75
file=".jobs/$key"
signature=$(printf '%s\0' "$PWD" "$@" | sha256sum | cut -d' ' -f1)
if [[ -e "$file.job" ]]; then
    [[ $(cat "$file.sha256") == "$signature" ]] || { echo "different request for $key" >&2; exit 2; }
    cat "$file.job"
    exit 0
fi
if [[ -e "$file.intent" ]]; then
    echo "unresolved submission for $key, reconcile with Slurm before retry" >&2
    exit 75
fi
# Nested submissions inherit the launcher's SLURM_MEM_PER_* via --export=ALL.
# The child allocation will set its own value. Keep SBATCH_* and CLI options.
unset SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
printf '%s\n' "$signature" >"$file.sha256"
date -u +%FT%TZ >"$file.intent"
sbatch --parsable "$@" >"$file.response"
id=$(cut -d';' -f1 "$file.response")
[[ "$id" =~ ^[0-9]+$ ]] || exit 3
printf '%s\n' "$id" >"$file.tmp"
mv "$file.tmp" "$file.job"
cat "$file.job"
