"""Read archived CPU panels. Positive differences mean better placement."""
import argparse
import gzip
import json
from collections import Counter
from math import sqrt
from pathlib import Path
from statistics import mean, median, stdev


def load_panel(path):
    rows = {}
    files = sorted(path.glob("candidate-*.json.gz"))
    if not files:
        raise ValueError(f"No shards in {path}")
    contract = policy = None
    for file in files:
        with gzip.open(file) as stream:
            data = json.load(stream)
        key = tuple(data[k] for k in ("engine", "bank", "seed_manifest", "precision"))
        if contract is not None and (contract, policy) != (key, data["policy_sha256"]):
            raise ValueError(f"Mixed shards in {path}")
        contract, policy = key, data["policy_sha256"]
        for row in data["rows"]:
            seed = row["seed"]
            if seed in rows or row["rank"] not in range(1, 9):
                raise ValueError(f"Duplicate seed or invalid rank in {file}")
            rows[seed] = row
    return contract, policy, rows


def describe(rows):
    ranks = Counter(r["rank"] for r in rows)
    result = dict(n=len(rows), rank=mean(r["rank"] for r in rows),
                  ranks=[ranks[i] for i in range(1, 9)])
    for t in (8, 10, 12):
        frames = [f for r in rows for f in r["rounds"] if f["turn"] == t]
        if frames:
            result[t] = dict(n=len(frames), tier=mean(f["tier"] for f in frames),
                             five=sum(f["tier"] >= 5 for f in frames),
                             power=median(f["attack"] + f["health"] for f in frames))
    return result


def hero_transitions(rows):
    """Compare the same replay seat across consecutive turns in a game."""
    counts = {}
    for row in rows.values():
        frames = row["warband"]["installed"]
        heroes = {(f["turn"], f["seat"]): f["hero"] for f in frames}
        if len(heroes) != len(frames):
            raise ValueError("Duplicate installed seat and turn")
        for (turn, seat), hero in heroes.items():
            prior = heroes.get((turn - 1, seat))
            if prior is not None and hero is not None:
                c = counts.setdefault(turn, Counter())
                c["pairs"] += 1
                c["changed"] += int(hero != prior)
    return counts


def installed_specialists(rows, manifest):
    """Count installed boards, including seats the focal player never fought."""
    turns = manifest["splits"]["holdout"]["turns"]
    family = {(int(t), item["seed"]): item["family"]
              for t, info in turns.items() for item in info["provenance"]}
    bits = {"beast": 1, "undead": 256}
    counts = {}
    for row in rows.values():
        previous = {}
        for frame in row["warband"]["installed"]:
            name = family[frame["source_turn"], frame["donor"]]
            c = counts.setdefault(frame["turn"], Counter())
            c["total"] += 1
            c[name] += 1
            if name in bits and not (row["lobby"] & bits[name]):
                c["outside"] += 1
            prior = previous.get((frame["turn"] - 1, frame["seat"]))
            if prior is not None:
                c["adjacent"] += 1
                c["changed"] += int(name != prior)
            previous[frame["turn"], frame["seat"]] = name
    return counts


def compare(left, right):
    if left.keys() != right.keys():
        raise ValueError("Seed mismatch")
    for seed, row in left.items():
        if any(row[k] != right[seed][k] for k in ("seat", "lobby")):
            raise ValueError(f"Seat or lobby mismatch at {seed}")
    result = {}
    for group, mask, value in (("all", 0, 0), ("mech", 16, 16), ("other", 16, 0),
                               ("demon_no_mech", 18, 2), ("neither", 18, 0)):
        seeds = [s for s in left if left[s]["lobby"] & mask == value]
        if len(seeds) < 2:
            continue
        diff = [left[s]["rank"] - right[s]["rank"] for s in seeds]
        half = 1.96 * stdev(diff) / sqrt(len(diff))
        result[group] = dict(before=describe([left[s] for s in seeds]),
                             after=describe([right[s] for s in seeds]),
                             gain=mean(diff), ci95=[mean(diff)-half, mean(diff)+half])
        # Intercept-only sandwich variance with finite-cluster correction.
        gain = mean(diff)
        residuals = Counter()
        for seed, delta in zip(seeds, diff):
            residuals[left[seed]["lobby"]] += delta - gain
        n = len(residuals)
        result[group].update(lobbies=n, lobby_ci95=None)
        if n > 1:
            width = 1.96 * sqrt(n / (n - 1) * sum(x*x for x in residuals.values())) / len(diff)
            result[group]["lobby_ci95"] = [gain - width, gain + width]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", nargs=2, type=Path)
    parser.add_argument("--games", required=True, type=int)
    parser.add_argument("--manifest", type=Path, help="Optional LV5 pools/manifest.json")
    args = parser.parse_args()
    a, b = map(load_panel, args.panels)
    if a[0] != b[0] or len(a[2]) != args.games or args.games < 2:
        parser.error("Different contracts or unexpected game count")
    result = dict(contract=a[0], policies=[a[1], b[1]], groups=compare(a[2], b[2]))
    result["hero_transitions"] = hero_transitions(b[2])
    if args.manifest:
        manifest = json.loads(args.manifest.read_bytes())
        if manifest["splits"]["holdout"]["sha256"] != b[0][1]:
            parser.error("Wrong holdout manifest")
        result["installed"] = installed_specialists(b[2], manifest)
    print(json.dumps(result, indent=2))
