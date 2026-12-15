#!/bin/bash
# No real job submission. Run on Linux in a disposable test directory.
set -euo pipefail
script=$(realpath "${1:-$(dirname "$0")/../tools/nus/submit_once.sh}")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
mkdir bin
cat >bin/sbatch <<'FAKE'
#!/bin/bash
set -euo pipefail
[[ -z ${SLURM_MEM_PER_CPU+x} && -z ${SLURM_MEM_PER_GPU+x} && -z ${SLURM_MEM_PER_NODE+x} ]]
[[ $V == preserved && $1 == --parsable && $2 == --mem-per-cpu=1450M && $3 == run.sh ]]
echo called >>calls
echo 12345
FAKE
chmod +x bin/sbatch
export PATH="$work/bin:$PATH" V=preserved
export SLURM_MEM_PER_NODE=4096 SLURM_MEM_PER_CPU=1000 SLURM_MEM_PER_GPU=1000
for i in 1 2; do
    [[ $(bash "$script" eval --mem-per-cpu=1450M run.sh) == 12345 ]]
done
if bash "$script" eval --mem=4G run.sh 2>err; then exit 1; fi
grep -q "different request" err
[[ $(wc -l <calls) -eq 1 ]]
echo SUBMISSION_ENV_OK
