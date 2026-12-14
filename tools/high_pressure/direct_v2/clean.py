"""Partition updated Firestone originals once, before any outcome or weight fitting."""

import gzip
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

old, work, engine = (Path(os.environ[k]) for k in ("X", "V", "K"))
cards = json.loads((engine / "crates/taverngym/data/cards-37.2.json").read_bytes())["cards"]
with gzip.open(old / "raw.gz") as stream:
    legacy = {r["origin"]: r["split"] for r in map(json.loads, stream)}
with gzip.open(work / "data/raw.gz") as stream:
    parsed = list(map(json.loads, stream))
fresh_ids = {
    r.get("originalReviewId") or r["reviewId"]
    for r in json.loads((work / "data/feed.json").read_bytes())
}
seen = set()
parts, dates = {}, {}
bad, kept, audit = Counter(), Counter(), []
profiles = defaultdict(Counter)


def partition(row):
    origin = row["origin"]
    if origin in legacy:
        assert row["split"] == legacy[origin]
        return legacy[origin]
    assert row["split"] == "fresh" and origin in fresh_ids
    bucket = int(hashlib.sha256(("d2-pool/" + origin).encode()).hexdigest(), 16) % 5
    return ("train", "train", "train", "holdout", "fresh")[bucket]


def issue(row):
    board, turn = row["board"], row["turn"]
    if not 1 <= len(board) <= 7 or any(m["hp"] <= 0 or m["atk"] < 0 for m in board):
        return "invalid"
    if row.get("health") is not None and row["health"] <= 0:
        return "dead"
    # A proxy for a deserted board. Do not remove ordinary weak or compact builds.
    if turn >= 8 and len(board) <= 2 and row["raw_power"] <= 12:
        return "sparse_tiny"
    if row["raw_power"] >= 1000000:
        return "million"
    for m in board:
        assert 0 <= m["card"] < len(cards)
        card = cards[m["card"]]
        name = card["normal"] or card["id"]
        if name in ("PRE15_136022", "S15_NIGHTMARE_MEMORY"):
            return "recursive_nightmare"
        # A pre-update shield cannot be distinguished from one granted in play.
        if row["date"] <= "2026-12-10" and card["name"] == "Timewarped Sea Glass":
            return "legacy_sea_glass"
    return None


with gzip.GzipFile("clean.gz", "wb", mtime=0) as dst:
    for r in parsed:
        o = r["origin"]
        key = (o, r["turn"], r["role"])
        assert key not in seen
        seen.add(key)
        split = r["split"] = partition(r)
        assert parts.setdefault(o, split) == split
        dates[o] = r["date"]
        reason = issue(r)
        if reason:
            bad[reason] += 1
            audit.append([*key, reason])
            continue
        kept[split] += 1
        profiles[split][r["turn"]] += 1
        dst.write((json.dumps(r, separators=(",", ":")) + "\n").encode())

assert set(legacy) <= parts.keys()
summary = {
    "raw": len(parsed),
    "removed": bad,
    "kept": kept,
    "origins": Counter(parts.values()),
    "added": Counter(v for k, v in parts.items() if k not in legacy),
    "added_dates": Counter(v for k, v in dates.items() if k not in legacy),
    "per_turn": profiles,
}
assert sum(bad.values()) + sum(kept.values()) == len(parsed)
Path("quarantine.json").write_text(json.dumps(audit))
Path("sources.json").write_text(json.dumps(parts, sort_keys=True))
Path("summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary))
