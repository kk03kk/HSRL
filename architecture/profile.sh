#!/bin/bash
set -eu
bin=${1:-src/target/release/examples/rollout}
export LC_ALL=C ROLLOUT=both
lscpu | grep -E 'Model name|Thread|L1|L2|L3'
sha256sum "$bin"
"$bin" p1.jsonl 0 16 1 time
readelf -h "$bin" | grep -E 'Type|Entry'
perf record -e cycles:u -F 997 -o hot.data -- "$bin" p1.jsonl 0 96 1 time &&
perf report -i hot.data --stdio --no-children --percent-limit 0.5 > hot.txt
objdump -d --no-show-raw-insn "$bin" | awk '$2 ~ /^j/ && $2 !~ /^jmp/ && $3 ~ /^[0-9a-f]+$/ {sub(":","",$1);print $1,$3}' > jumps.txt
