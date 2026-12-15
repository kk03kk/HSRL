#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
sha256sum --quiet -c frozen.sha256
(cd "$N";sha256sum --quiet -c eval.sha256 parent.sha256 dual.sha256 scoring.sha256)
(cd "$V/package";sha256sum --quiet -c frozen.sha256 receipts.sha256)
case "$(cat phase)" in
  selection|final) export EVAL_RT="$V/build/candidate/runtime" ;;
  legacy|control) export EVAL_RT="$N/studyFork13/candidate/runtime" ;;
  *) exit 2 ;;
esac
python3 -B panel.py setup
export LANES="$SLURM_NTASKS"
dir="$PWD/scores"
srun --kill-on-bad-exit=1 --cpu-bind=cores bash "$EVAL_RT/run.sh" "$EVAL_RT" "$SLURM_SUBMIT_DIR/paired_run.py" "$dir"
bash "$EVAL_RT/run.sh" "$EVAL_RT" "$SLURM_SUBMIT_DIR/paired_run.py" "$dir" finish
python3 -B "$N/stats.py" "$dir"
for k in a b;do
  python3 -B final_comp_report.py --panel "$dir/$k" --contract "$dir/$k/$k.json" --seeds "$dir/paired.json" --cards "$X/tier/crates/taverngym/data/cards-37.2.json" --guide-version 2026-12-13 --output "guides/$k"
done
python3 -B panel.py audit |tee audit.log
sha256sum results.json audit.log guides/{a,b}/{summary.json,report.md,boards.jsonl.gz} scores/{stats,comparison,paired,replacements,a,b}.json scores/{a,b}/candidate-*.json.gz >receipts.sha256
