#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath "${1:?Provide the release evaluation directory}")
project="$HOME/projects/HSRL"
audits="$project/artifacts/audits"
bootstrap=$(realpath "${HSRL_RELEASE_BOOTSTRAP:?Provide the verified release bootstrap directory}")
source="$audits/37.2-t1-seven-warband-v1/banks-valid-1241243"
training="$audits/37.2-seven-seat-ppo-short-20261201/train-banks/B"
deps="$bootstrap/target/release/deps"
cd "$root"
sha256sum --quiet -c bank-code.sha256
test "$(sha256sum "$source/holdout.jsonl" | cut -d' ' -f1)" = 6f095647ffffb1cb8ab2bf34be1f201d80533ca040f6cd0157ef0ee884062c2f
test "$(sha256sum "$training/bank.jsonl" | cut -d' ' -f1)" = 34c89cf96e18bef69ee4bdc396223b0d2402da5ceded36bdf87ad42905db7669
native=("$deps"/libtaverngym-*.rlib)
json=("$deps"/libserde_json-*.rlib)
test "${#native[@]}" = 1 && test "${#json[@]}" = 1
"$HOME/.cargo/bin/rustc" --edition=2024 -O -L "dependency=$deps" \
    --extern "taverngym=${native[0]}" --extern "serde_json=${json[0]}" release_warband.rs -o release-warband-validate
mkdir banks
./release-warband-validate "$source/holdout.jsonl" banks/holdout.jsonl banks/holdout-tracks.json > banks/holdout-proof.json &
holdout=$!
./release-warband-validate "$training/bank.jsonl" banks/train.jsonl banks/train-tracks.json > banks/train-proof.json &
train=$!
wait "$holdout"
wait "$train"
python3 - <<'PY'
import json
from pathlib import Path

directory = Path('banks')
train, holdout = (json.loads((directory / f'{name}-tracks.json').read_bytes()) for name in ('train', 'holdout'))
assert not train.keys() & holdout.keys()
for name in ('train', 'holdout'):
    proof = json.loads((directory / f'{name}-proof.json').read_bytes())
    assert min(proof['minimum_natural_donors_t1_t14']) >= 7, (name, proof)
print(f'Approved {len(train)} training and {len(holdout)} holdout donors')
PY
sha256sum banks/*.jsonl banks/*-tracks.json banks/*-proof.json > banks.sha256
