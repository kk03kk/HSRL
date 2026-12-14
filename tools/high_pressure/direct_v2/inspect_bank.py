import collections
import gzip
import itertools
import json
import os
import random
import subprocess
import sys
from pathlib import Path

v = Path(os.environ["V"])
sys.path.insert(0, os.environ["F"])
from bank_lib_v2 import frame_payload, scale_rich_record

summary = {}
for sp in ("train", "holdout"):
    q = json.loads((v / (sp + "B") / "pool/stats.json").read_bytes())
    for k in ("base", "crest", "bridge") if sp == "train" else ("neutral",):
        summary[k] = {
            "score": [round(x[k]["fresh_score"], 4) for x in q.values()],
            "cut": sum(x[k]["fresh_cutoffs"] for x in q.values()),
            "calib_cut": sum(x.get("cutoffs", 0) for x in q.values()),
            "ess_min": min(x[k]["ess"] / x["n"] for x in q.values()),
            "borrowed": [x["borrowed"] for x in q.values()][-1],
        }
print(summary, flush=True)
rejected = {
    (o, t, r): why for o, t, r, why in json.loads((v / "clean/quarantine.json").read_bytes())
}
decks = collections.defaultdict(list)
with gzip.open(v / "data/raw.gz") as stream:
    for r in map(json.loads, stream):
        key = (r["origin"], r["turn"], r["role"])
        if rejected.get(key) == "recursive_nightmare":
            decks[r["turn"]].append(r)
masks = [sum(1 << j for j in x) for x in itertools.combinations(range(10), 5)]
rng = random.Random(261214)
total = cuts = 0
for t, raw in decks.items():
    frames = [frame_payload(scale_rich_record(r, 1.0)) for r in raw]
    Path("cases").write_text("".join(json.dumps(x) + "\n" for x in frames))
    req = []
    for i, a in enumerate(frames):
        for j, b in enumerate(frames[:i]):
            if raw[i]["origin"] == raw[j]["origin"]:
                continue
            valid = [
                m
                for m in masks
                if all(not u["races"] & 1023 or u["races"] & m for u in a["board"] + b["board"])
            ]
            if valid:
                req.append(f"{i} {j} {t} {rng.randrange(1 << 50)} 8 {rng.choice(valid)}\n")
    if not req:
        continue
    z = subprocess.run(
        [str(v / "build/duel"), "cases", "8"],
        input="".join(req),
        capture_output=True,
        text=True,
        check=True,
    )
    assert len(z.stdout.splitlines()) == len(req)
    total += 8 * len(req)
    cuts += sum(8 - sum(map(int, s.split()[:3])) for s in z.stdout.splitlines())
summary["nightmare_stress"] = [total, cuts]
print("stress", total, cuts)
Path("summary.json").write_text(json.dumps(summary, indent=2))
