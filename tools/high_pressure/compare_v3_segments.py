"""Compare three verified greedy panels on identical seats and five-tribe lobbies."""
import gzip
import itertools
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


def ranks(folder):
    rows = []
    for index in range(100):
        with gzip.open(folder / f"candidate-{index}.json.gz", "rt") as f:
            rows.extend((r["seed"], r["seat"], r["lobby"], r["rank"]) for r in json.load(f)["rows"])
    assert len(rows) == len({r[0] for r in rows}) == 3000
    return rows


def difference(left, right, points):
    blocks = defaultdict(list)
    for a, b in zip(left, right, strict=True):
        assert a[:3] == b[:3]
        blocks[a[2]].append(points[b[3] - 1] - points[a[3] - 1])
    stats = [(sum(block), len(block)) for block in blocks.values()]
    rng = random.Random(3728941)
    rep = []
    for _ in range(6000):
        total, count = map(sum, zip(*rng.choices(stats, k=len(stats))))
        rep.append(total / count)
    rep.sort()
    return dict(delta=sum(total for total, _ in stats) / len(left), ci95=[rep[149], rep[5849]])


def coverage(metrics, matched):
    wins = metrics["routes"].get("wins", {})
    total = sum(wins.values())
    known = [v for k, v in wins.items() if k not in ("unassigned", "no_matching_recruit_end") and v]
    return dict(champions=total, identified=sum(known), observed=len(known), won_three=sum(n >= 3 for n in known),
                matched_champions=matched, matched_expected_routes=sum(
                    1 - math.comb(total - n, matched) / math.comb(total, matched) for n in known))


def training_summary(stage):
    endpoint = json.loads((stage / "endpoint.json").read_bytes())
    records = [json.loads(p.read_bytes()) for p in (stage / "training").glob("iteration-*.json")]
    records.sort(key=lambda r: r["iteration"])
    assert records and records[-1]["iteration"] == endpoint["iteration"]
    assert len(records) == records[-1]["iteration"] - records[0]["iteration"] + 1
    seconds = sum(sum(r["sampling"][k] for k in ("rollout_seconds", "update_seconds", "checkpoint_seconds"))
                  for r in records)
    games = sum(r["sampling"]["terminal_events"] for r in records)
    def window(rows):
        metrics = [r["sampling"]["fields"]["seven"] for r in rows]
        phase = [m["recruit_phases"]["12"] for m in metrics]
        reached = sum(p["reached"] for p in phase)
        return dict(entropy=mean(r["optimization"]["entropy"] for r in rows),
                    score=mean(m["utility"] for m in metrics), first=mean(m["first"] for m in metrics),
                    high_tier_at_T12=sum(p["tier5_plus"] for p in phase) / reached if reached else None)
    return dict(complete_batches=len(records), endpoint=endpoint["iteration"], games=games,
                timed_batch_games_per_second=games / seconds, first_50=window(records[:50]),
                last_50=window(records[-50:]))


def main(work):
    plan = json.loads((work / "37.2-v3-nine-hour.json").read_bytes())
    panels, metrics, results = {}, {}, {}
    for n in range(1, 4):
        stage = work / f"seg{n}"
        name = f"{3 * n}h"
        results[name] = json.loads((stage / "paired-results.json").read_bytes())
        panels[name] = ranks(stage / "candidate")
        metrics[name] = results[name]["all"]["candidate"]
    metrics["8941"] = results["3h"]["all"]["baseline"]
    matched = min(sum(m["routes"].get("wins", {}).values()) for m in metrics.values())
    out = dict(per_stage=results, training={f"{3*n}h": training_summary(work / f"seg{n}") for n in range(1, 4)},
               winning_routes={k: coverage(m, matched) for k, m in metrics.items()},
               between_segments={f"{a}_to_{b}": difference(panels[a], panels[b], plan["placement_utility"])
                                 for a, b in itertools.combinations(panels, 2)})
    pending = work / "nine-hour-results.pending"
    pending.write_text(json.dumps(out, indent=2) + "\n")
    pending.replace(work / "nine-hour-results.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

