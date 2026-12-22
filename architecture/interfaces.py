"""Summarize the PyO3 bridge and process-level scaling reruns."""

import json
import sys
from pathlib import Path
from statistics import median

from report import speed, write

root, out = map(Path, sys.argv[1:3])


def rows(name):
    return [json.loads(r) for r in (root / f"{name}.jsonl").read_text().splitlines()]


bridge = rows("bridge")
shards = rows("shards")
assert len(bridge) == 52 and len(shards) == 36
pairs = []
scales = []
for i in range(2):
    subset = [r for r in bridge if r["panel"] == i and not r["warm"]]
    a, b = ([r for r in subset if r["variant"] == k] for k in range(2))
    assert len(a) == len(b) == 12 and all(
        x["offset"] == y["offset"] and x["choices"] == y["choices"] for x, y in zip(a, b)
    )
    ratios = sorted(100 * (speed(y) / speed(x) - 1) for x, y in zip(a, b))
    pairs.append(
        (
            i,
            median(map(speed, a)),
            median(map(speed, b)),
            median(ratios),
            ratios[2],
            ratios[9],
            sum(x > 0 for x in ratios),
        )
    )
    data = [r for r in shards if r["panel"] == i]
    base = [r["elapsed"] for r in data if r["kind"] == "one"]
    for label in ["one", "shared", "shards"]:
        test = [r["elapsed"] for r in data if r["kind"] == label]
        gains = [x / y for x, y in zip(base, test, strict=True)]
        assert len(gains) == 6
        scales.append((i, label, median(test) * 1e-9, median(gains), min(gains), max(gains)))
write(out / "bridge.csv", "panel before_dps after_dps gain_pct lo_pct hi_pct wins", pairs)
write(out / "shards.csv", "panel kind median_seconds speedup min max", scales)
write(
    out / "bridge_pairs.csv",
    "panel offset variant choices observe_ns step_ns",
    [
        [r[x] for x in ("panel", "offset", "variant", "choices", "observe_ns", "step_ns")]
        for r in bridge
        if not r["warm"]
    ],
)
write(
    out / "shard_times.csv",
    "panel round kind choices elapsed_ns",
    [[r[x] for x in ("panel", "round", "kind", "choices", "elapsed")] for r in shards],
)
