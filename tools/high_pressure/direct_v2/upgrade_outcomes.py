"""Split Tier 5 wins into late upgrades, early upgrades and early non-Hammer boards."""

import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from tools.hsrl_score.paired_lobby import load_panel
else:
    from paired_lobby import load_panel


def read(path):
    return json.loads(path.read_bytes())


def breakdown(rows, guides, catalog, expected):
    counts = {group: Counter() for group in ("all", "mech", "other")}
    labels = Counter()
    with gzip.open(guides / "boards.jsonl.gz") as stream:
        boards = {int(z["seed"]): z for z in map(json.loads, stream)}
    assert len(rows) == 3000 and set(boards) == set(rows)
    for seed, row in rows.items():
        board = boards[seed]
        assert seed % 8 == row["seat"] and row["rank"] == board["rank"]
        turn = next((f["turn"] for f in row["rounds"] if f["tier"] >= 5), None)
        timing = "low" if turn is None else ("early" if turn <= 10 else "late")
        win = row["rank"] == 1
        valid = board["comp"] != "终局快照待核"
        units = [catalog[u["card"] & 65535] for u in row["terminal"]["board"]]
        hammer = any(u["name_zh"] == "硬锤英雄" for u in units)
        high = any(u["tier"] in (5, 6) for u in units)
        retained = valid and high and not hammer and timing == "early"
        if win and retained:
            labels[board["comp"]] += 1
        for group in ("all", "mech" if row["lobby"] & 16 else "other"):
            c = counts[group]
            c[timing] += 1
            c[timing + "_wins"] += int(win)
            c[timing + "_tail"] += int(row["rank"] >= 7)
            c["high_hammer_wins"] += int(valid and hammer and timing != "low" and win)
            c["late_hammer_wins"] += int(valid and hammer and timing == "late" and win)
            c["early_retained"] += int(retained)
            c["early_retained_wins"] += int(retained and win)
            c["early_retained_tail"] += int(retained and row["rank"] >= 7)
            c["invalid_wins"] += int(not valid and win)
    assert counts["all"]["early_wins"] == expected
    return {"groups": counts, "early_retained_winners": labels}


def report(folder, cards):
    result = read(folder / "results.json")
    ref = read(folder / "scores/paired.json")
    deck = read(cards)["cards"]
    by_id = {c["id"]: c for c in deck}
    catalog = [by_id[c.get("normal") or c["id"]] for c in deck]
    output = {}
    for i, side in enumerate("ab"):
        key, policy, rows = load_panel(folder / "scores" / side)
        guides = folder / "guides" / side
        meta = read(guides / "summary.json")
        assert meta["policy_sha256"] == policy and key[1] == result["bank"]
        assert hashlib.sha256(cards.read_bytes()).hexdigest() == meta["cards_sha256"]
        assert key[2] == result["seed_sha256"] == meta["seed_manifest"]
        assert set(rows) == set(ref)
        output[side] = breakdown(rows, guides, catalog, result["all"]["early_win"]["totals"][i])
        for group, c in output[side]["groups"].items():
            for k, val in (
                ("t10", c["early"]),
                ("high_win", c["early_wins"] + c["late_wins"]),
                ("win", c["early_wins"] + c["late_wins"] + c["low_wins"]),
                ("tail", c["early_tail"] + c["late_tail"] + c["low_tail"]),
            ):
                assert val == result[group][k]["totals"][i]
        output[side]["iteration"] = meta["iteration"]
    return output


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1]), Path(sys.argv[2])), ensure_ascii=False, indent=2))
