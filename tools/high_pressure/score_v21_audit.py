"""Compare V2.1 development or research-confirmation shards by paired lobby."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

UTILITY = np.array([10, 5, 0, -1, -2, -4, -7, -10])


def load_shards(paths):
    games, identity = {}, None
    teacher = Counter()
    for path in paths:
        data = json.loads(path.read_bytes())
        key = tuple(data.get(k) for k in ("engine", "bank_sha256", "split", "early", "late", "switch_turn"))
        key += (data.get("teacher") is not None, data.get("opening_buy"), data.get("midpoint", False),
                tuple(sorted(data.get("policy_hashes", {}).items())))
        if identity is not None and key != identity:
            raise ValueError("Mixed policy, bank or evaluation settings across shards")
        identity = key
        teacher.update(data.get("teacher") or {})
        for row in data["games"]:
            seed = row["seed"]
            if seed in games or type(row["rank"]) is not int or not 1 <= row["rank"] <= 8:
                raise ValueError(f"Invalid or duplicated game {seed}")
            games[seed] = row
    if not games:
        raise ValueError("No completed games")
    return games, identity, teacher


def paired(left, right):
    if left.keys() != right.keys():
        raise ValueError("Pairing requires identical game seeds")
    delta, lobby = [], []
    for seed, a in left.items():
        b = right[seed]
        if (a["seat"], a["lobby"]) != (b["seat"], b["lobby"]):
            raise ValueError(f"Pair changed seat or lobby at {seed}")
        delta.append(UTILITY[b["rank"]-1] - UTILITY[a["rank"]-1])
        lobby.append(a["lobby"])
    return interval(delta, lobby)


def interval(delta_tenths, lobbies):
    groups, ids = np.unique(lobbies, return_inverse=True)
    sizes = np.bincount(ids)
    sums = np.bincount(ids, weights=delta_tenths)
    rng = np.random.default_rng(372021)
    draws = []
    for _ in range(24):
        indices = rng.integers(0, len(groups), size=(1000, len(groups)))
        draws.extend(sums[indices].sum(1) / (10 * sizes[indices].sum(1)))
    return dict(games=len(ids), lobbies=len(groups), delta=float(np.mean(delta_tenths)/10),
                ci95=np.quantile(draws, [.025, .975]).tolist())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", type=Path, nargs="+", required=True)
    cli.add_argument("--candidate", type=Path, nargs="+", required=True)
    args = cli.parse_args()
    left, before, _ = load_shards(args.baseline)
    right, after, counts = load_shards(args.candidate)
    if before[:3] != after[:3]:
        raise ValueError("Run same-environment comparisons within one split")
    print(json.dumps(dict(baseline=before, candidate=after, **paired(left, right), teacher=counts), indent=2))
