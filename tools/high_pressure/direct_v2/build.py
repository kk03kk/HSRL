"""Direct, lobby-conditioned combat calibration for schema 5 rich replay banks.
Run once per split using the counted, mask-aware duel binary. No stat scaling.
"""

import gzip
import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

root = Path(os.environ["V"])
sys.path.insert(0, os.environ["F"])
from bank_lib_v2 import frame_payload, scale_rich_record

split = sys.argv[1]
assert split in ("train", "holdout")
rng = random.Random(3722260263 + int(split == "holdout"))
masks = [sum(1 << i for i in s) for s in itertools.combinations(range(10), 5)]
with gzip.open(root / "clean/clean.gz") as stream:
    raw = list(map(json.loads, stream))
origins = sorted({x["origin"] for x in raw})
origin_id = {o: i + 1 for i, o in enumerate(origins)}
assert len(origins) == len({(x["split"], x["origin"]) for x in raw})
header = json.loads((Path(os.environ["W"]) / "bank/pools/train.jsonl").open().readline())
out = Path(os.environ["SLURM_SUBMIT_DIR"]) / "pool"
out.mkdir(parents=True, exist_ok=False)
levels = ["base", "crest", "bridge"] if split == "train" else ["neutral"]
# T8 through T16. Same raw pool, unchanged stats and draws before T8.
curves = {
    "base": [55, 55, 60, 60, 60, 60, 60, 60, 60],
    "crest": [55, 55, 60, 50, 50, 50, 50, 50, 50],
    "bridge": [50, 50, 52, 55, 55, 55, 53, 52, 50],
    "neutral": [50] * 9,
}
trace = []


def dump(x):
    return json.dumps(x, separators=(",", ":"), allow_nan=False)


def combat(t, requests):
    seed = rng.randrange(1 << 50)
    buf = "".join(f"{i} {j} {t} {seed + 2 * k} 2 {m}\n" for k, (i, j, m) in enumerate(requests))
    p = subprocess.run(
        [str(root / "build/duel"), str(out / "frames"), "16"],
        input=buf,
        check=False,
        text=True,
        capture_output=True,
    )
    if p.returncode:
        raise RuntimeError(p.stderr[-800:])
    res = np.fromstring(p.stdout, sep=" ", dtype=np.int64).reshape(-1, 6)[:, :3]
    assert len(res) == len(requests) and (res.sum(1) <= 2).all()
    return res


def score(x):
    return (x[..., 0] + x[..., 2] * 0.5) / np.maximum(x.sum(-1), 1)


def compatible(x, m):
    return all(not v["races"] & 1023 or v["races"] & m for v in x["board"])


def fit(q, validation, eligible, target):
    # Keep each donor's probability positive, cap concentration across levels.
    lo, hi = -4.0, 6.0
    for _ in range(22):
        beta = (lo + hi) * 0.5
        w = np.exp(np.clip(beta * (q - 0.5), -2, 2))
        mass = eligible @ w
        estimate = np.mean((eligible @ (validation * w)) / mass)
        if estimate < target:
            lo = beta
        else:
            hi = beta
    w = np.rint(10000 * w / w.max()).astype(int)
    return w, float(estimate), float(w.sum() ** 2 / (w @ w))


rows = {lv: [] for lv in levels}
stats = {}
ranges = []
for t in range(1, 17):
    local = [x for x in raw if x["turn"] == t and x["split"] == split]
    fresh = [x for x in raw if x["turn"] == t and x["split"] == "fresh"]
    original_n = len(local)
    # Exclude records that cannot match ANY legal five-tribe lobby.
    local = [x for x in local if any(compatible(x, m) for m in masks)]
    native = len(local)
    if t == 16:
        # Extend only with real late-game boards. Never include two versions
        # of the same donor seat, or use borrowed boards as strength references.
        keys = {(x["origin"], x["role"]) for x in local}
        local.extend(
            x
            for x in raw
            if x["split"] == split
            and x["turn"] == 15
            and x["tier"] >= 5
            and (x["origin"], x["role"]) not in keys
            and any(compatible(x, m) for m in masks)
        )
    trace.extend([t, x["turn"], origin_id[x["origin"]], x["role"]] for x in local)
    xs = local + fresh
    frames = [frame_payload(scale_rich_record(x, 1.0)) for x in xs]
    assert all(
        [(m["atk"], m["hp"]) for m in f["board"]] == [(m["atk"], m["hp"]) for m in x["board"]]
        for x, f in zip(xs, frames)
    )
    (out / "frames").write_text("".join(dump(f) + "\n" for f in frames))
    n = len(local)
    elig = np.array([[compatible(x, m) for x in xs] for m in masks])
    live = [np.flatnonzero(a[:n]).tolist() for a in elig]
    ref = [(np.flatnonzero(a[n:]) + n).tolist() for a in elig]
    peers = [[i for i in a if i < native] for a in live]
    assert min(len({xs[i]["origin"] for i in a}) for a in peers) >= 2
    cover = min(len({xs[i]["origin"] for i in ls}) for ls in live)
    assert cover >= 8, (t, cover)
    ranges.append([1, max(x["raw_power"] for x in local)])
    stats[t] = {
        "n": n,
        "excluded": original_n - native,
        "borrowed": n - native,
        "origins": len({x["origin"] for x in local}),
        "min_sources": cover,
        "fresh": len(fresh),
        "dates": dict(Counter(x["date"] for x in local)),
    }
    if t >= 4:
        req = []
        for i, x in enumerate(local):
            choices = np.flatnonzero(elig[:, i]).tolist()
            assert choices, (t, i)
            for h in rng.choices(choices, k=72):
                j = rng.choice(peers[h])
                while xs[j]["origin"] == x["origin"]:
                    j = rng.choice(peers[h])
                req.append((i, j, masks[h]))
        res = combat(t, req).reshape(n, 72, 3)
        q = score(res[:, :48].sum(1))
        val = score(res[:, 48:].sum(1))
        assert (res[:, 48:].sum((1, 2)) > 0).all()
        if (res.sum(2) < 2).any():
            with (out / "cutoffs.jsonl").open("a") as log:
                for idx in np.flatnonzero(res.sum(2).ravel() < 2):
                    i, j, mask = req[idx]
                    print(dump([t, i, int(j), mask]), file=log)
        stats[t]["cutoffs"] = int(2 * n * 72 - res.sum())
    for lv in levels:
        target = 0.50 if t <= 7 else curves[lv][t - 8] / 100
        if t < 4:
            w = np.full(n, 10000)
            estimate = None
            ess = n
        else:
            w, estimate, ess = fit(q, val, elig[:, :n].astype(float), target)
        assert ess >= n * 0.30, (t, lv, ess, n)
        for i, x in enumerate(local):
            seed = 2 * origin_id[x["origin"]] + int(x["role"] == "opponent")
            rows[lv].append(dict(turn=t, seed=seed, draw_weight=int(w[i]), **frames[i]))
        # Independent references never enter fitting.
        pairs = []
        for h, m in enumerate(masks):
            if not ref[h]:
                continue
            ii = rng.choices(live[h], weights=w[live[h]].tolist(), k=24)
            jj = rng.choices(ref[h], k=24)
            pairs.extend(zip(ii, jj, [m] * 24))
        z = combat(t, pairs)
        by_mask = z.reshape(-1, 24, 3).sum(1)
        stats[t][lv] = {
            "target": target if t >= 4 else None,
            "fit": estimate,
            "ess": ess,
            "fresh_masks": len(by_mask),
            "fresh_score": float(score(by_mask).mean()),
            "fresh_cutoffs": int(2 * len(pairs) - z.sum()),
        }
    print(t, n, cover, stats[t][levels[0]], flush=True)
    (out / "stats.json").write_text(dump(stats))
for lv, items in rows.items():
    p = out / (lv + ".jsonl")
    with p.open("w") as f:
        print(dump(dict(header, ranges=ranges, finale_rank_lock=False)), file=f)
        for x in items:
            print(dump(x), file=f)
    print(lv, hashlib.sha256(p.read_bytes()).hexdigest())

(out / "trace.json").write_text(dump(trace))
