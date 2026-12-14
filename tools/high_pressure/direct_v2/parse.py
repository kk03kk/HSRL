import gzip
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

F = Path(os.environ["F"])
sys.path.insert(0, str(F))
import parse_all_human_rich as src
from parse_combat import CardLookup, parse_side

lookup = CardLookup(F)
ids, tribes = src.load_id_to_orig()
dates = {}
for path in [
    Path("feed.json"),
    F / "feed-latest.json",
    *sorted(F.parent.glob("37.2-firestone-refresh-*/metadata*.json"), reverse=True),
    F.parent / "37.2-firestone-refresh-20261204/feed.json",
]:
    for r in json.loads(path.read_bytes()):
        key = r["reviewId"]
        orig = r.get("originalReviewId") or key
        ids[key] = orig
        dates.setdefault(orig, str(r.get("originalCreationDate") or r.get("creationDate"))[:10])
        if len(set(r.get("bgsAvailableTribes") or [])) == 5:
            tribes[key] = set(r["bgsAvailableTribes"])
split = json.loads((F / "origin_split_v2.json").read_bytes())
sources = {}
for f in [*sorted((F / "raw_stats").glob("*.stats")), *sorted(Path("fresh").glob("*.stats"))]:
    sources.setdefault(ids[f.stem], f)
with gzip.open(F / "parsed_t4_14_rich.jsonl.gz") as stream:
    masks = {x["origin"]: x["lobby"] for x in map(json.loads, stream)}
bits = {}
pairs = [(tribes[k], masks[o]) for k, o in ids.items() if o in masks and k in tribes]
for tribe in set.union(*(t for t, m in pairs)):
    bit = 1023
    for ts, m in pairs:
        bit &= m if tribe in ts else ~m
    assert bit.bit_count() == 1
    bits[tribe] = bit
assert len(set(bits.values())) == 10
with gzip.open("raw.gz", "wt") as out:
    cnt = Counter()
    bad = Counter()
    for orig, f in sorted(sources.items()):
        key = f.stem
        s = split.get(orig, "fresh")
        b = f.read_bytes()
        v = json.loads(gzip.decompress(b) if b[:2] == bytes([31, 139]) else b)
        hp = {
            int(k): {r["turn"]: r["value"] for r in values}
            for k, values in (v.get("hpOverTurn") or {}).items()
        }
        a = v.get("faceOffs") or []
        h = v.get("battleResultHistory") or []
        if len(a) != len(h):
            continue
        turns = defaultdict(list)
        for fo, br in zip(a, h):
            info = br.get("battleInfo") or {}
            state = info.get("gameState") or {}
            t = state.get("currentTurn")
            ts = set(state.get("validTribes") or [])
            if t not in range(1, 17) or len(ts) != 5 or ts != tribes.get(key, ts) or ts - set(bits):
                continue
            turns[t].append((fo, info, sum(bits[x] for x in ts)))
        for t, items in turns.items():
            if len(items) != 1:
                continue
            fo, info, mask = items[0]
            for role, sidekey in [("uploader", "playerBoard"), ("opponent", "opponentBoard")]:
                side = info.get(sidekey) or {}
                pl = side.get("player") or {}
                seat = fo.get("opponentPlayerId", -1)
                if role == "opponent" and (
                    (pl.get("hpLeft") is not None and pl["hpLeft"] <= 0)
                    or (
                        t >= 7
                        and fo.get("opponentCardId") == pl.get("cardId")
                        and hp.get(seat, {}).get(t - 1, 1) <= 0
                    )
                ):
                    continue
                if not side.get("board"):
                    continue
                p = parse_side(side, lookup, legacy=False)
                if not p or not p["board"] or len(p["board"]) != len(side["board"]):
                    bad["partial"] += 1
                    continue
                power = sum(m["atk"] + m["hp"] for m in p["board"])
                if not 1 <= power <= src.T1_3_MAX_PWR.get(t, 10**12) or not 1 <= p["tier"] <= 7:
                    continue
                cnt[t, s] += 1
                print(
                    json.dumps(
                        dict(
                            **p,
                            turn=t,
                            lobby=mask,
                            origin=orig,
                            role=role,
                            split=s,
                            date=dates.get(orig, "unknown"),
                            raw_power=power,
                        ),
                        separators=(",", ":"),
                    ),
                    file=out,
                )
print(cnt, bad)
