#!/usr/bin/env bash
set -euo pipefail
root=$(realpath "$1")
previous=$(realpath "$2")
cd "$root"
(cd "$previous" && sha256sum --quiet -c banks.sha256)
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --manifest-path "$root/source/Cargo.toml" --locked --release -p taverngym --features season15 --example release_warband
tmp=$(mktemp -d "$root/banks-stage-XXXXXXXX")
build="${CARGO_TARGET_DIR:-$root/source/target}/release/examples/release_warband"
for split in train holdout; do
    "$build" "$previous/banks/$split.jsonl" "$tmp/$split.jsonl" "$tmp/$split-tracks.json" "$split" > "$tmp/$split-proof.json" &
    if [[ $split == train ]]; then train=$!; else holdout=$!; fi
done
wait "$train"; wait "$holdout"
python3 - "$tmp" "$root" "$previous" <<'PY'
import json
from pathlib import Path
import sys

stage, root, previous = map(Path,sys.argv[1:])
sets = []
for split in ("train","holdout"):
    proof = json.loads((stage/f"{split}-proof.json").read_bytes())
    tracks = json.loads((stage/f"{split}-tracks.json").read_bytes())
    assert proof["tracks"] == len(tracks) and min(proof["minimum_natural_donors_t1_t14"]) >= 7
    sets.append(set(tracks))
    print(split, proof["tracks"], proof["frames"], len(proof["quarantined"]), len(proof["fresh_donors"]))
assert not sets[0] & sets[1]
plan = json.loads((previous/"ppo-inputs/arena.json").read_bytes())
assert set(plan) == {"seven"} and plan["seven"]["seats"] == 7
plan["seven"]["bank"] = str(root/"banks/train.jsonl")
(stage/"arena.json").write_text(json.dumps(plan,indent=2)+"\n")
PY
test ! -e "$root/banks"
mv "$tmp" "$root/banks"
sha256sum banks/*.jsonl banks/*.json > banks.sha256
