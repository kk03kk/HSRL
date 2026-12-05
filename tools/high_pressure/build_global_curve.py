"""Build source-isolated global combat pools from real recruit-end snapshots."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path

from build_t12_pool import digest, flags, power, read


RANGES = ((3, 6), (3, 6), (9, 16), (15, 25), (28, 50), (52, 75), (85, 150),
          (130, 260), (400, 700), (800, 1200), (2000, 3000), (4000, 5000),
          (5000, 7000), (7000, 9000), (9000, 11000), (11000, 13000),
          (13000, 15000), (15000, 17000), (17000, 19000), (19000, 21000))
SHIELD_ENGINES = {"PRE15_134549", "PRE15_134547", "PRE15_135699", "BGS_071",
                  "PRE15_135916", "PRE15_136298", "PRE15_136296", "PRE15_135013"}
FOCAL_LIMIT_PER_TURN = 300


def frozen_tracks(receipt):
    bank = Path(receipt["bank"])
    assert not receipt["natural_stats_changed"] and digest(bank) == receipt["sha256"]
    with bank.open("rb") as stream:
        header = json.loads(next(stream))
        assert header["schema"] == 3 and header["patch"] == "37.2-hsrl"
        for raw in stream:
            row = json.loads(raw)
            lobby, label, natural_end = receipt["anchors"][str(row["seed"])]
            assert row["lobby"] == lobby
            yield row["seed"], lobby, label, enumerate(row["frames"][:natural_end], 1)


def recorded_tracks(path, *, from_turn):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("budget_turns", 0) > 1:
                continue
            frames = row["frames"][:20]
            if len(frames) < from_turn:
                continue
            assert all(f["turn"] == t for t, f in enumerate(frames, 1))
            yield (row["seed"], row["lobby"], row["source"],
                   ((f["turn"], f["player"]) for f in frames[from_turn - 1:]))


def eligible(board, banned, turn, limits):
    if not board or len(board) > 7:
        return None
    shields = sum(bool(flags(m) & 2 or m["shield_hits"]) for m in board)
    poison = sum(bool(flags(m) & 48) for m in board)
    # Magnetic has no combat effect once a unit is on the board. Single Taunts are ordinary.
    marked = sum(bool(flags(m) & ~(1 | 128)) for m in board)
    if (shields > 1 or poison > 1 or shields + poison > 1 or marked > 3
        or any(m["shield_hits"] > 1 for m in board)
        or any((cid & 0xffff) in banned for m in board for cid in
               (m["card"], *m["attached"], *m.get("gained_dr", ()), *m.get("temporary_deathrattles", ())))
        or (turn >= 7 and 2 * sum(m["races"] == 16 for m in board) > len(board))):
        limits["special_mechanic"] += 1
        return None
    if any(m["atk"] < 0 or not 0 < m["hp"] <= m["max_hp"] for m in board):
        limits["invalid_stats"] += 1
        return None
    return shields, poison, marked


def scaled(frame, target):
    board = deepcopy(frame["board"])
    old = power(board)
    if target != old:
        fields = [(m, field) for m in board for field in ("atk", "hp") if m[field] > 0]
        values = [m[k] for m, k in fields]
        # Largest remainder apportionment with one point reserved for every positive stat.
        remainder = target - len(fields)
        raw_weights = [v - 1 for v in values]
        weight_total = sum(raw_weights)
        if not weight_total:
            raw_weights, weight_total = values, sum(values)
        parts = [divmod(remainder * w, weight_total) for w in raw_weights]
        extras = target - sum(v + 1 for v, _ in parts)
        add = set(sorted(range(len(parts)), key=lambda i: -parts[i][1])[:extras])
        for i, (m, field) in enumerate(fields):
            m[field] = parts[i][0] + 1 + (i in add)
        for before, after in zip(frame["board"], board, strict=True):
            after["max_hp"] = max(after["hp"], round(before["max_hp"] * target / old))
            after["peak_atk"], after["peak_hp"] = after["atk"], after["hp"]
            for field in ("temp_atk", "temp_hp"):
                if field in after:
                    after[field] = round(before[field] * target / old)
    for m in board:
        m["pool_copies"] = 0
        m.pop("pool_parts", None)
        m.pop("mods", None)
    assert power(board) == target
    return dict(tier=frame["tier"], board=board)


def identity(board):
    return tuple(sorted((m["card"] & 0xffff, m["golden"]) for m in board))


def race(board):
    races = Counter(m["races"] for m in board if m["races"] and m["races"].bit_count() == 1)
    return races.most_common(1)[0][0] if races else 0


def choose(candidates, used):
    groups = defaultdict(list)
    for row in candidates.values():
        if row["shape"] not in used:
            groups[row["race"]].append(row)
    # Stable order, with low-keyword boards ahead of strong combat keywords.
    for rows in groups.values():
        rows.sort(key=lambda r: (r["marked"] > 1, bool(r["shields"] or r["poison"]),
                                 r["group_hash"]), reverse=True)
    selected = []
    soft_cap = max(1, FOCAL_LIMIT_PER_TURN // 12)
    specials = 0
    while groups and len(selected) < FOCAL_LIMIT_PER_TURN:
        for key in sorted(groups, key=lambda key: (key not in (2, 128), key)):
            rows = groups[key]
            if not rows or len(selected) == FOCAL_LIMIT_PER_TURN:
                continue
            row = rows.pop()
            high_keyword = row["shields"] or row["poison"]
            if high_keyword and specials >= max(soft_cap // 4, len(selected) // 8):
                continue
            specials += bool(high_keyword)
            selected.append(row)
        groups = {key: rows for key, rows in groups.items() if rows}
    # Very late source diversity is scarcer. The hard special-mechanic filter still applies.
    if len(selected) < 8:
        selected_ids = {r["seed"] for r in selected}
        rest = [r for r in candidates.values() if r["seed"] not in selected_ids and r["shape"] not in used]
        selected.extend(sorted(rest, key=lambda r: (r["marked"], r["group_hash"]))[:8 - len(selected)])
    ordinary = [r for r in selected if not (r["shields"] or r["poison"])]
    special = [r for r in selected if r["shields"] or r["poison"]]
    allowed = max(8 - len(ordinary), len(ordinary) // 7)
    return ordinary + special[:allowed]


def build(a):
    cards = read(a.cards)["cards"]
    banned = {i for i,c in enumerate(cards) if (c.get("normal") or c["id"]) in SHIELD_ENGINES}
    assert len(banned) >= len(SHIELD_ENGINES)
    a.output.mkdir(parents=True, exist_ok=True)
    receipts = {split:read(a.v6 / "banks" / f"{split}.json") for split in ("train","holdout")}
    refs = read(a.long / "long-reference.json")
    occupied = set()
    used_shapes = defaultdict(set)
    output = {}
    for split in ("holdout", "train"):
        pool = defaultdict(dict)
        limits = defaultdict(Counter)
        seen = set()
        def collect(tracks):
            for seed,lobby,source,frames in tracks:
                if seed in seen:
                    continue
                if seed in occupied or str(seed) in receipts["holdout" if split=="train" else "train"]["anchors"]:
                    raise ValueError(f"Cross-split donor {seed}")
                seen.add(seed)
                for turn, frame in frames:
                    lo,hi = RANGES[turn-1]
                    b=frame["board"]
                    result=eligible(b,banned,turn,limits[turn])
                    if result is None:
                        continue
                    p=power(b)
                    if turn<=6 and not lo<=p<=hi:
                        continue
                    if p <= 0:
                        continue
                    shields,poison,marked=result
                    shape=identity(b)
                    stable=sha256(f"global-curve:{turn}:{seed}".encode()).hexdigest()
                    row=dict(seed=seed,lobby=lobby,source=source,frame=frame,raw_power=p,
                             shields=shields,poison=poison,marked=marked,
                             shape=shape,race=race(b),group_hash=stable)
                    prev=pool[turn].get(shape)
                    # Under equal mechanics prefer a plausible source strength and independent copy.
                    score=lambda r:(r["shields"]+r["poison"],r["marked"],
                                    abs(max(lo,min(hi,r["raw_power"]))-r["raw_power"])/max(r["raw_power"],lo),r["group_hash"])
                    if prev is None or score(row)<score(prev):
                        pool[turn][shape]=row
        collect(frozen_tracks(receipts[split]))
        ref_name="holdout-reference" if split=="holdout" else "training-reference"
        source=a.long / f"{ref_name}.jsonl.gz"
        assert digest(source)==refs[ref_name]["sha256"]
        collect(recorded_tracks(source,from_turn=14))
        if split=="train":
            for source in sorted(a.donors.glob("donors-*.jsonl.gz")):
                collect(recorded_tracks(source,from_turn=7))
        if a.supplement:
            for source in sorted(a.supplement.glob(f"{split}-*.jsonl.gz")):
                collect(recorded_tracks(source,from_turn=15))
        occupied.update(seen)
        path=a.output / f"{split}.jsonl"
        manifest={}
        header=dict(schema=5,patch=receipts[split]["patch"],card_table=receipts[split]["card_table"],ranges=RANGES)
        with path.open("w",encoding="utf8") as out:
            print(json.dumps(header,separators=(",",":")),file=out)
            for turn,(lo,hi) in enumerate(RANGES,1):
                used=used_shapes[turn] if turn>=7 else set()
                rows=choose(pool[turn],used)
                if len(rows)<8:
                    raise ValueError(f"{split} T{turn}: only {len(rows)} qualifying independent compositions "
                                     f"({len(pool[turn])} before split deduplication)")
                used.update(r["shape"] for r in rows)
                rows.sort(key=lambda r:r["group_hash"])
                records=[]
                for i,row in enumerate(rows):
                    target=lo+(hi-lo)*(2*i+1)//(2*len(rows)) if turn>=7 else row["raw_power"]
                    frame=scaled(row["frame"],target)
                    print(json.dumps(dict(turn=turn,seed=row["seed"],**frame),separators=(",",":")),file=out)
                    records.append({k:row[k] for k in ("seed","lobby","source","raw_power","race","shields","poison","marked")}
                                   | dict(power=target,ratio=round(target/row["raw_power"],6)))
                manifest[turn]=dict(n=len(rows),eligible=len(pool[turn]),min_power=min(r["power"] for r in records),
                                    max_power=max(r["power"] for r in records),
                                    scaled=sum(r["power"]!=r["raw_power"] for r in records),
                                    shields=sum(r["shields"] for r in records),poison=sum(r["poison"] for r in records),
                                    provenance=records,rejected=limits[turn])
        output[split]=dict(sha256=digest(path),path=path.name,turns=manifest)
        print(split,[(t,r["n"],r["shields"],r["poison"]) for t,r in manifest.items()],flush=True)
    target=a.output/"manifest.json"
    target.write_text(json.dumps(dict(ranges=RANGES,late_source_rounds=[18,19,20],splits=output),indent=2)+"\n",
                      encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("v6","long","donors","cards","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--supplement",type=Path)
    build(parser.parse_args())
