"""Compare two arena runs of the same frozen policy and complete-lobby seeds."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

from score_v13 import paired_interval


def load(folder):
    games = {}
    identity = None
    draws = Counter()
    for path in sorted(folder.glob("shard-*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            shard = json.load(stream)
        if identity is None:
            identity = shard["identity"]
        assert shard["identity"] == identity
        draws.update(shard["draws"])
        for row in shard["rows"]:
            assert row["seed"] not in games and 1 <= row["rank"] <= 8
            games[row["seed"]] = row
    return identity, games, dict(draws)


def summarize(games, reward):
    counts = Counter(row["rank"] for row in games.values())
    rounds = defaultdict(lambda: dict(power=[], damage=[], results=Counter(), reach=0))
    finals = defaultdict(list)
    all_finales, repeat_fights, entered_finales = [], [], 0
    for row in games.values():
        trace = row["warband"]
        installed = {(board["turn"], board["seat"]): board for board in trace["installed"]}
        numbers = Counter(turn for turn, _ in installed)
        combats = trace["focal_combats"]
        opponents = {f["turn"]: f["opponent"] for f in combats}
        entered_finales += any(numbers[fight["turn"]] == 1 for fight in combats)
        for fight in combats:
            turn, seat = fight["turn"], fight["opponent"]
            measure = rounds[turn]
            measure["reach"] += 1
            if seat is None:
                continue
            current = installed[turn, seat]
            measure["power"].append(current["power"])
            measure["results"].update((fight["outcome"],))
            if fight["outcome"] == "loss":
                measure["damage"].append(fight["damage"])
            prior = installed.get((turn - 1, seat))
            if numbers[turn] == 1 and prior:
                relative = current["power"] / prior["power"] - 1
                finals[turn].append(relative)
                all_finales.append(relative)
                if opponents.get(turn - 1) == seat:
                    repeat_fights.append(relative)
    n = len(games)
    rounds = {
        t: dict(reach=values["reach"], outcomes=dict(values["results"]),
                median_opponent_power=median(values["power"]) if values["power"] else None,
                median_defeat_damage=median(values["damage"]) if values["damage"] else None)
        for t, values in sorted(rounds.items())
    }
    return dict(
        ranks=[counts[r] for r in range(1, 9)],
        avg_place=sum(r * m for r, m in counts.items()) / n,
        hsrl_score=sum(reward[r - 1] / 10 * m for r, m in counts.items()) / n,
        budget_turns=sum(row["budget_turns"] for row in games.values()),
        rounds=rounds,
        finals=dict(games=entered_finales, comparable_encounters=len(all_finales), drops=sum(v < 0 for v in all_finales),
                    consecutive_focal_rematches=len(repeat_fights),
                    rematch_drops_over_5pct=sum(v < -.050000001 for v in repeat_fights),
                    drops_over_5pct=sum(v < -.050000001 for v in all_finales),
                    drops_over_20pct=sum(v < -.200000001 for v in all_finales),
                    worst=min(all_finales, default=None), median_change=median(all_finales) if all_finales else None,
                    by_turn={t: dict(n=len(v), worst=min(v), median=median(v)) for t, v in sorted(finals.items())}),
    )


def main(args):
    old, left, draws_left = load(args.baseline)
    new, right, draws_right = load(args.candidate)
    assert len(left) == len(right) == 1000 and left.keys() == right.keys()
    assert all(old[field] == new[field] for field in ("iteration", "policy", "seed_manifest", "ghost_policy"))
    assert old["bank"] != new["bank"]
    release = json.loads(args.release.read_bytes())
    panel = release["evaluation"]
    reward = panel["placement_reward_tenths"]
    assert reward == [10, 5, 0, -1, -2, -4, -7, -10]
    pairs = defaultdict(list)
    for seed, row in left.items():
        other = right[seed]
        assert all(row[key] == other[key] for key in ("seed", "seat", "lobby"))
        pairs[row["lobby"]].append(reward[other["rank"] - 1] - reward[row["rank"] - 1])
    assert len(pairs) == panel["lobbies"]
    bootstrap = panel["paired_bootstrap"]
    result = dict(old=old, new=new, games=len(left), reward_tenths=reward,
                  paired_ci95=paired_interval(pairs, bootstrap["resamples"], bootstrap["seed"]),
                  delta=sum(map(sum, pairs.values())) / (10 * len(left)),
                  baseline=summarize(left, reward), candidate=summarize(right, reward),
                  draws=dict(baseline=draws_left, candidate=draws_right))
    assert result["candidate"]["finals"]["drops_over_5pct"] == 0
    assert result["candidate"]["finals"]["comparable_encounters"] == draws_right["finale"]
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "candidate", "release", "output"):
        parser.add_argument(field, type=Path)
    main(parser.parse_args())
