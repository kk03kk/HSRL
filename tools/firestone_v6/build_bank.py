"""Project audited natural v4 tracks to fixed board and Tavern Tier frames."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HORIZON = 20
GROWTH_PERMILLE = {10: 150, 11: 150, 12: 137, 13: 113, 14: 100, 15: 100,
                   16: 80, 17: 60, 18: 40, 19: 30, 20: 20}
MAX_STAT = 2**31 - 1
NORMAL_SOURCES = ("ppo-stage-", "teacher-", "firestone-teacher-")


def write_json(path, payload):
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    draft.replace(path)


def source_frame(p):
    board = p["board"]
    if len(board) > 7 or len({m["eid"] for m in board}) != len(board) or not 1 <= p["tier"] <= 7:
        raise ValueError("invalid size, entities or Tavern Tier")
    for m in board:
        if (not m["eid"] or m["atk"] < 0 or not 0 < m["hp"] <= m["max_hp"]
            or m["destroyed"] or m["combat_only"] or m["killed_by"]):
            raise ValueError("invalid recruit-end minion")
        m["pool_copies"] = 0
        m.pop("pool_parts", None)
        m.pop("mods", None)
    return {"tier": p["tier"], "board": board}


def extend(anchor, turn, anchor_turn):
    frame = deepcopy(anchor)
    numerator, denominator = 1, 1
    for t in range(anchor_turn + 1, turn + 1):
        numerator *= 1000 + GROWTH_PERMILLE[t]
        denominator *= 1000

    def scale(value):
        return min(MAX_STAT, (value * numerator + denominator // 2) // denominator)

    for m in frame["board"]:
        for key in ("atk", "hp", "max_hp"):
            m[key] = scale(m[key])
        m["peak_atk"], m["peak_hp"] = m["atk"], m["hp"]
    return frame


def quantiles(xs):
    return np.percentile(xs, [10, 25, 50, 75, 90]).round(2).tolist() if xs else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "holdout"))
    args = parser.parse_args()
    root = Path.cwd()
    source_dir = root.parent / "37.2-firestone-v4-prep-20261203/banks"
    source = source_dir / f"{args.split}.jsonl"
    receipt = json.loads((source_dir / f"{args.split}.json").read_bytes())
    bank = root / f"banks/{args.split}.jsonl"
    draft = bank.with_suffix(".partial")
    bank.parent.mkdir(exist_ok=True)
    source_hash, output_hash = sha256(), sha256()
    counts, excluded, by_lobby, anchors = Counter(), Counter(), Counter(), {}
    power, original, growth = defaultdict(list), defaultdict(list), defaultdict(list)
    with source.open("rb") as inp, draft.open("wb") as out:
        header_line = inp.readline()
        source_hash.update(header_line)
        header = json.loads(header_line)
        assert header["schema"] == 1 and header["patch"] == "37.2-hsrl"

        def emit(row):
            line = (json.dumps(row, separators=(",", ":")) + "\n").encode()
            output_hash.update(line)
            out.write(line)

        emit(dict(header, schema=3))
        for line in inp:
            source_hash.update(line)
            row = json.loads(line)
            label = row["source"]
            if not label.startswith(NORMAL_SOURCES):
                excluded["source:" + label.split("-")[0] + "-" + label.split("-")[1]] += 1
                continue
            seed, lobby, raw = row["seed"], row["lobby"], row["frames"]
            assert seed not in anchors and lobby.bit_count() == 5 and lobby & ~1023 == 0
            if len(raw) < 9 or any(f["turn"] != i for i, f in enumerate(raw, 1)):
                excluded["incomplete"] += 1
                continue
            try:
                frames = [source_frame(f["player"]) for f in raw[:HORIZON]]
            except ValueError as exc:
                excluded[str(exc)] += 1
                continue
            end = len(frames)
            anchor = frames[-1]
            if not anchor["board"] and end < HORIZON:
                excluded["empty_terminal_board"] += 1
                continue
            for t in range(end + 1, HORIZON + 1):
                frames.append(extend(anchor, t, end))
            anchors[seed] = [lobby, label, end]
            by_lobby[lobby] += 1
            counts[label] += 1
            previous = None
            for t, f in enumerate(frames, 1):
                p = sum(m["atk"] + m["hp"] for m in f["board"])
                power[t].append(p)
                original[t].append(t <= end)
                if previous is not None:
                    growth[t].append((p + 1) / (previous + 1))
                previous = p
            emit({"seed": seed, "lobby": lobby, "frames": frames})
    assert source_hash.hexdigest() == receipt["sha256"]
    assert len(by_lobby) == 252 and min(by_lobby.values()) >= 7
    draft.replace(bank)
    turns = {t: {"n": len(xs), "q": quantiles(xs), "natural": sum(original[t]),
                 "extended": len(xs) - sum(original[t]), "growth_q": quantiles(growth[t]),
                 "growth_half_or_lower": sum(g <= .5 for g in growth[t])} for t, xs in power.items()}
    write_json(root / f"banks/{args.split}.json", {
        "schema": 3, "patch": header["patch"], "card_table": header["card_table"],
        "split": args.split, "bank": str(bank), "sha256": output_hash.hexdigest(),
        "source_sha256": source_hash.hexdigest(), "source_bank": str(source),
        "tracks": len(anchors), "bytes": bank.stat().st_size, "horizon": HORIZON,
        "sources": counts, "excluded": excluded, "by_lobby": by_lobby, "turns": turns,
        "growth_per_mille": GROWTH_PERMILLE, "anchors": anchors,
        "sampling": "uniform-without-replacement", "natural_stats_changed": False,
    })
    write_json(root / f"banks/{args.split}-arena.json", {"seven": {
        "bank": str(bank), "mixed": True, "seats": 7, "start": 1, "level": 0, "mode": "board-replay-t1",
    }})
    print(args.split, len(anchors), min(by_lobby.values()), excluded, bank.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
