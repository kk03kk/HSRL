"""Summarize actual focal combats, not all boards available to the sampler."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .paired_lobby import hero_transitions, load_panel
else:
    from paired_lobby import hero_transitions, load_panel


def summarize(rows):
    by_turn = defaultdict(Counter)
    poison = Counter()
    for row in rows.values():
        me = row["seat"]
        # Kw::VENOMOUS and Kw::POISONOUS on the focal terminal board only.
        poison[sum(bool((m["kw"] | m["bonus_kw"]) & 48) for m in row["terminal"]["board"])] += 1
        seats = defaultdict(set)
        for f in row["warband"]["installed"]:
            assert f["seat"] != me
            seats[f["turn"]].add(f["seat"])
        for c in row["warband"]["focal_combats"]:
            t = c["turn"]
            stats = by_turn[t]
            stats["combats"] += 1
            stats["live_replays"] += len(seats[t])
            stats["direct_matches"] += c["opponent"] in seats[t]
            stats[c["outcome"]] += 1
            if c["outcome"] == "loss":
                stats["received"] += c["damage"]
            for k in ("venom_kills", "shields_lost", "deathrattles", "summons", "reborns"):
                stats[k] += c["mechanism"][k] > 0
    return {
        "games": len(rows),
        "terminal_poison_histogram": dict(sorted(poison.items())),
        "rank": sum(r["rank"] for r in rows.values()) / len(rows),
        "ranks": [sum(r["rank"] == i for r in rows.values()) for i in range(1, 9)],
        "by_turn": dict(sorted(by_turn.items())),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--games", type=int, required=True)
    args = parser.parse_args()
    contract, policy, rows = load_panel(args.panel)
    if len(rows) != args.games:
        parser.error("Incomplete panel")
    output = {"contract": contract, "policy": policy, "heroes": hero_transitions(rows)}
    for key, mask, value in [("all", 0, 0), ("mech", 16, 16), ("other", 16, 0), ("neither", 18, 0)]:
        group = {s: r for s, r in rows.items() if r["lobby"] & mask == value}
        if group:
            output[key] = summarize(group)
    print(json.dumps(output, indent=2))
