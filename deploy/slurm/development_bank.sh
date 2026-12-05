#!/usr/bin/env bash
set -euo pipefail
run=$(realpath "${1:?frozen development bank directory}")
qualified=$(realpath "${2:?formal bank directory}")
cd "$run"
case "${3:?build, shard or verify}" in
    build)
        export PATH="$HOME/.cargo/bin:$PATH"
        mkdir -p shards
        cargo build --manifest-path source/Cargo.toml --locked --release -p taverngym --features season15 --example release_warband
        cp "${CARGO_TARGET_DIR:-$run/source/target}/release/examples/release_warband" validate
        ;;
    shard)
        index=${SLURM_ARRAY_TASK_ID:?requires array indices 0..15}
        [[ "$index" -ge 0 && "$index" -lt 16 ]]
        mode=natural
        if ((index >= 8)); then mode=reserve; index=$((index - 8)); fi
        jobs=()
        for offset in 0 1 2 3; do
            id=$((index * 4 + offset))
            ./validate "$mode" development "$id" 32 "shards/$mode-$id.jsonl" &
            jobs+=($!)
        done
        for job in "${jobs[@]}"; do wait "$job"; done
        ;;
    verify)
        (cd "$qualified" && sha256sum --quiet -c banks.sha256)
        staging=$(mktemp -d "$run/verified-XXXXXXXX")
        head -n 1 "$qualified/banks/holdout.jsonl" > "$staging/natural.jsonl"
        cat shards/natural-*.jsonl >> "$staging/natural.jsonl"
        ./validate "$staging/natural.jsonl" "$staging/development.jsonl" "$staging/development-tracks.json" \
            development shards/reserve-*.jsonl > "$staging/development-proof.json"
        python3 - "$staging" "$qualified/banks" <<'PY'
import json
import sys
from pathlib import Path

dev, formal = map(Path, sys.argv[1:])
ids = set(json.loads((dev/"development-tracks.json").read_bytes()))
proof = json.loads((dev/"development-proof.json").read_bytes())
assert proof["tracks"] == len(ids) == 2 * 7 * 252
assert proof["minimum_natural_donors_t1_t14"] == [7]*14 and proof["reserved_through_turn"] == 100
for split in ("train", "holdout"):
    assert ids.isdisjoint(json.loads((formal/(split+"-tracks.json")).read_bytes()))
PY
        (cd "$staging" && sha256sum development.jsonl development-tracks.json development-proof.json > banks.sha256)
        mkdir -p "$qualified/development-eval"
        ln -sT "$staging" "$qualified/development-eval/banks"
        ;;
    calibrate)
        # Reuse the frozen historical calibration split and the separately verified long-game reserve.
        previous=$(realpath "${4:?development reserve source directory}")
        gold=$(realpath "${5:?original launch validation directory}")
        original=$(cat "$HOME/projects/HSRL/artifacts/audits/37.2-t1-seven-warband-v1/banks-ready.txt")
        echo "40dcd38f41911fda8ab445c14cb88225af723fe944ed637b52af139d40a2cddd  $original/calibration.jsonl" | sha256sum --quiet -c -
        (cd "$qualified" && sha256sum --quiet -c banks.sha256)
        mkdir -p development-eval/banks migration
        bank="$run/development-eval/banks"
        "$gold/release-warband-validate" "$original/calibration.jsonl" migration/public.jsonl \
            migration/public-tracks.json > migration/public-proof.json
        "$previous/validate" migration/public.jsonl migration/launch.jsonl migration/launch-tracks.json \
            development > migration/launch-proof.json
        "$previous/validate" migration/launch.jsonl "$bank/development.jsonl" "$bank/development-tracks.json" \
            development "$previous"/shards/reserve-*.jsonl > "$bank/development-proof.json"
        python3 - "$bank" "$qualified" <<'PY'
from collections import Counter
import json
from pathlib import Path
import sys

bank, run = map(Path, sys.argv[1:])
tracks = json.loads((bank/"development-tracks.json").read_bytes())
proof = json.loads((bank/"development-proof.json").read_bytes())
assert len(tracks) == proof["tracks"] and min(proof["minimum_natural_donors_t1_t14"]) >= 7
assert proof["reserved_through_turn"] == 100
sources = Counter(row[1] for row in tracks.values())
assert sources["reserve-launch"] == 1764 and sources["ppo-stage-6"] and sources["teacher-Adaptive"]
for split in ("train","holdout"):
    assert tracks.keys().isdisjoint(json.loads((run/"banks"/(split+"-tracks.json")).read_bytes()))
seeds = json.loads((run/"development-eval/manifest.json").read_bytes())
assert all(str(row["seed"]) not in tracks for panel in ("mirror","warband") for row in seeds[panel])
(bank/"sources.json").write_text(json.dumps(sources,indent=2)+"\n")
PY
        (cd "$bank" && sha256sum development.jsonl development-tracks.json development-proof.json sources.json > banks.sha256)
        cp "$qualified/development-eval/manifest.json" development-eval/manifest.json
        for part in package training parents; do ln -sT "$qualified/$part" "$run/$part"; done
        sha256sum "$gold/release-warband-validate" "$previous/validate" > validators.sha256
        ;;
    *) exit 2 ;;
esac
