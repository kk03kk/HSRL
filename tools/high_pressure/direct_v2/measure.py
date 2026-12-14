"""Check the boards actually faced, including tier constraints and survival selection."""

import gzip
import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

root = Path(os.environ["V"])
out = Path(os.environ["SLURM_SUBMIT_DIR"])
sys.path.insert(0, os.environ["F"])
from bank_lib_v2 import frame_payload, scale_rich_record

rows = {
    r["seed"]: r for k in range(8) for r in json.loads((out / f"exposed-{k}.json").read_bytes())
}
assert len(rows) == 504
faced = defaultdict(list)
transitions = tail = 0
for row in rows.values():
    installed = {}
    for frame in row["warband"]["installed"]:
        t, p = frame["turn"], frame["seat"]
        prev = installed.get((t - 1, p))
        if prev:
            transitions += 1
            assert frame["tier"] >= prev["tier"]
            if t > 16:
                tail += 1
                assert prev["donor"] == frame["donor"]
        installed[t, p] = frame
    for fight in row["warband"]["focal_combats"]:
        t = fight["turn"]
        frame = installed.get((t, fight["opponent"]))
        if frame and t <= 16:
            faced[t].append((frame["donor"], row["lobby"]))
summary = {"transitions": transitions, "tail": tail, "by_turn": {}}
rng = random.Random(372216)
fresh = defaultdict(list)
with gzip.open(root / "clean/clean.gz") as src:
    for r in map(json.loads, src):
        if r["split"] == "fresh":
            fresh[r["turn"]].append(frame_payload(scale_rich_record(r, 1.0)))
boards = defaultdict(dict)
with (root / "trainB/pool/bridge.jsonl").open() as stream:
    next(stream)
    for b in map(json.loads, stream):
        boards[b["turn"]][b["seed"]] = b
for t in sorted(faced):
    ids = {v: k for k, v in enumerate(boards[t])}
    pool = list(boards[t].values()) + fresh[t]
    frames = out / "probe-frames.jsonl"
    frames.write_text("".join(json.dumps(b) + "\n" for b in pool))
    req = []
    for donor, mask in faced[t]:
        eligible = [
            i
            for i, b in enumerate(fresh[t], len(ids))
            if all(not m["races"] & 1023 or m["races"] & mask for m in b["board"])
        ]
        if eligible:
            for j in rng.choices(eligible, k=6):
                req.append(f"{ids[donor]} {j} {t} {rng.randrange(1 << 50)} 2 {mask}\n")
    if not req:
        continue
    output = subprocess.check_output(
        [root / "build/duel", frames, "6"], input="".join(req), text=True
    )
    results = [list(map(int, line.split())) for line in output.splitlines()]
    assert len(results) == len(req)
    w, l, d = [sum(col) for col in list(zip(*results))[:3]]
    n = w + l + d
    rec = {
        "faced": len(faced[t]),
        "measured": len(req) // 6,
        "donors": len({i for i, _ in faced[t]}),
        "wins": w,
        "losses": l,
        "draws": d,
        "cutoffs": len(req) * 2 - n,
        "score": (w + d * 0.5) / n,
    }
    print(t, rec, flush=True)
    summary["by_turn"][t] = rec
(out / "direct-exposure.json").write_text(json.dumps(summary, indent=2))
