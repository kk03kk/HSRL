"""Build source-isolated global T12 pools from witnessed recruit-end boards."""

import argparse
from collections import Counter
from copy import deepcopy
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random

TURN = 12
LOW, HIGH = 4500, 5500


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def power(board):
    return sum(m["atk"] + m["hp"] for m in board)


def flags(m):
    return m["kw"] | m["bonus_kw"]


def capture_inputs(v6, donors, split):
    receipt = read(v6 / "banks" / f"{split}.json")
    src = Path(receipt["bank"])
    if receipt["natural_stats_changed"] or digest(src) != receipt["sha256"]:
        raise ValueError("Expected frozen v6 boards with unchanged natural stats")
    with src.open("rb") as stream:
        header = json.loads(next(stream))
        for line in stream:
            row = json.loads(line)
            lobby, label, end = receipt["anchors"][str(row["seed"])]
            if row["lobby"] != lobby:
                raise ValueError("Original lobby differs from its receipt")
            if end >= TURN:
                yield header, row["seed"], lobby, label, "v6-natural-" + split, row["frames"][TURN-1]
    if split == "train":
        for path in sorted(donors.glob("donors-*.jsonl.gz")):
            with gzip.open(path, "rt", encoding="utf8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if len(row["frames"]) < TURN or row["budget_turns"] > 1:
                        continue
                    frame = row["frames"][TURN-1]
                    if frame["turn"] != TURN or row["source"] != "ppo-2424-live-teachers":
                        raise ValueError("Unexpected source checkpoint or round")
                    yield header, row["seed"], row["lobby"], row["source"], path.name, frame["player"]


def candidate(raw, causes):
    board = deepcopy(raw["board"])
    raw_power = power(board)
    shields = sum(bool(flags(m) & 2 or m["shield_hits"]) for m in board)
    poison = sum(bool(flags(m) & 48) for m in board)
    races = Counter(m["races"] for m in board if m["races"].bit_count() == 1)
    dominant = races.most_common(1)[0][0] if races else 0
    if shields > 2 or poison > 1 or 2 * races[16] > len(board):
        causes["keywords_or_mech_majority"] += 1
        return None
    if any(m["atk"] < 0 or not 0 < m["hp"] <= m["max_hp"] for m in board):
        causes["invalid_stats"] += 1
        return None
    if not LOW <= raw_power <= HIGH:
        causes["outside_native_power_band"] += 1
        return None
    for m in board:
        m["pool_copies"] = 0
        m.pop("pool_parts", None)
        m.pop("mods", None)
    total = power(board)
    if not LOW <= total <= HIGH or not 1 <= len(board) <= 7:
        raise ValueError("Invalid T12 result")
    return dict(tier=raw["tier"], board=board), dict(raw_power=raw_power, power=total, ratio=1,
                                                   shields=shields, poison=poison, dominant=dominant)


def build(args):
    args.output.mkdir(parents=True, exist_ok=True)
    cards = read(args.card_table)["cards"]
    manifest, accepted, source_sets = {}, {}, {}
    used = set()
    for split in ("holdout", "train"):
        causes = Counter()
        candidates = []
        source_sets[split] = set()
        for header, seed, lobby, source, archive, raw in capture_inputs(args.v6, args.donors, split):
            assert header["schema"] == 3 and header["patch"] == "37.2-hsrl" and lobby.bit_count() == 5
            if seed in source_sets[split]:
                raise ValueError(f"Duplicate source game {seed}")
            source_sets[split].add(seed)
            if (value := candidate(raw, causes)) is not None:
                frame, meta = value
                item = dict(seed=seed, **frame)
                info = dict(seed=seed, lobby=lobby, turn=TURN, source=source, archive=archive, **meta)
                tie = sha256(f"t12:{seed}".encode()).hexdigest()
                candidates.append((tie, item, info))
        bank_rows, metadata = [], []
        for _, item, info in sorted(candidates):
            # Reordering or rebuffing the same cards does not count as a second lineup.
            kind = tuple(sorted((m["card"] & 0xffff, m["golden"]) for m in item["board"]))
            if kind in used:
                causes["duplicate_lineup"] += 1
                continue
            used.add(kind)
            bank_rows.append(item)
            metadata.append(info)
        if len(bank_rows) < 7:
            raise ValueError(f"Only {len(bank_rows)} distinct boards in {split}")
        path = args.output / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n"
                                for row in [dict(header, schema=4, turn=TURN), *bank_rows]), encoding="utf8")
        tally = Counter((i["source"], "original" if i["ratio"] == 1 else "calibrated") for i in metadata)
        manifest[split] = dict(path=path.name, sha256=digest(path), count=len(metadata),
                               original=sum(i["ratio"] == 1 for i in metadata),
                               calibrated=sum(i["ratio"] != 1 for i in metadata),
                               dominant=Counter(i["dominant"] for i in metadata),
                               shields=Counter(i["shields"] for i in metadata),
                               poison=Counter(i["poison"] for i in metadata),
                               sources=[dict(source=s, kind=k, count=n) for (s,k),n in sorted(tally.items())],
                               seen=len(source_sets[split]), rejected=causes, provenance=metadata)
        accepted[split] = list(zip(bank_rows, metadata, strict=True))
    if source_sets["train"] & source_sets["holdout"]:
        raise ValueError("Original donor games overlap across splits")
    receipt = dict(turn=TURN, range=[LOW,HIGH], card_table_header=header["card_table"],
                   card_json_sha256=digest(args.card_table), splits=manifest)
    (args.output / "manifest.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf8")
    rng = random.Random(12125500)
    samples = []
    for split,n in (("train",4),("holdout",2)):
        for item,meta in rng.sample(accepted[split],n):
            lineup = []
            for m in item["board"]:
                card = cards[m["card"] & 0xffff]
                abilities = [flag for flag in ("Battlecry", "Deathrattle") if f"{flag}:" in card["text"]]
                if m["gained_dr"] or any("Deathrattle:" in cards[c & 0xffff]["text"] for c in m["attached"]):
                    if "Deathrattle" not in abilities:
                        abilities.append("Deathrattle")
                lineup.append(dict(card=card["id"], name=card["name_zh"], tier=m["tier"], atk=m["atk"],
                                   hp=m["hp"], golden=m["golden"], flags=flags(m), shield_hits=m["shield_hits"],
                                   abilities=abilities, attachments=[cards[c & 0xffff]["name_zh"] for c in m["attached"]]))
            samples.append(dict(split=split, tier=item["tier"], lineup=lineup, **meta))
    (args.output / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf8")
    print({split: {k: row[k] for k in ("count","original","calibrated","dominant","shields","poison")}
           for split,row in manifest.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("v6", "donors", "card_table", "output"):
        parser.add_argument(key, type=Path)
    build(parser.parse_args())
