"""Compare the predesignated endpoint with 8941 on the sealed full-lobby panel."""
import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def load(folder, expected, panel):
    scores = []
    for i in range(len(panel) // 30):
        with gzip.open(folder / f"candidate-{i}.json.gz", "rt") as stream:
            shard = json.load(stream)
        if any(shard[k] != v for k, v in expected.items()):
            raise ValueError(f"Identity mismatch in {folder}, shard {i}")
        for row, (seed, seat, lobby, *_) in zip(shard["rows"], panel[i*30:(i+1)*30], strict=True):
            if (row["seed"], row["seat"], row["lobby"]) != (seed, seat, lobby) or not 1 <= row["rank"] <= 8:
                raise ValueError(f"Invalid panel row for seed {seed}")
            scores.append({k: row[k] for k in ("seed", "seat", "lobby", "rank", "rounds", "terminal")})
    return scores


def summarize(rows, points, cards, canonical, classify):
    ranks = np.array([r["rank"] for r in rows])
    outcomes = defaultdict(Counter)
    for r in rows:
        term = r["terminal"]
        if term["agrees_with_last_end"]:
            board = [dict(card=cards[m["card"] & 65535]["id"], races=m["races"], attack=m["atk"],
                          health=m["hp"], shields=m["shield_hits"], keywords=m["kw"] | m["bonus_kw"])
                     for m in term["board"]]
            frame = r["rounds"][-1]
            report = classify(dict(r, formations=[], terminal=dict(term, board=board, turn=frame["turn"],
                                                                      tier=frame["tier"])), canonical)
            route = report["primary"]
        else:
            route = "no_matching_recruit_end"
        outcomes["all"][route] += 1
        if r["rank"] <= 4:
            outcomes["top4"][route] += 1
        if r["rank"] == 1:
            outcomes["wins"][route] += 1
    phases = {}
    for t in (8, 10, 12, 14):
        seen = [f for r in rows for f in r["rounds"] if f["turn"] == t]
        phases[t] = dict(reached=len(seen), tier5_plus=sum(f["tier"] >= 5 for f in seen),
                         median_power=float(np.median([f["attack"] + f["health"] for f in seen])) if seen else None)
    return dict(n=len(rows), score=float(points[ranks-1].mean()), rank=float(ranks.mean()),
                first=float(np.mean(ranks == 1)), top4=float(np.mean(ranks <= 4)),
                bottom2=float(np.mean(ranks >= 7)), routes=outcomes, phases=phases)


def main(args):
    sys.path.insert(0, str(args.project / "tools/hsrl_score"))
    from teaching_report import canonical_catalog, classify
    base = read(args.project / "deploy/37.2-v3.0.json")
    area = base["arena"]
    panel = base["evaluation"]
    ledger = args.project / base["artifacts"] / panel["placements"]
    if hashlib.sha256(ledger.read_bytes()).hexdigest() != panel["placements_sha256"]:
        raise ValueError("Baseline rank ledger digest differs")
    locked = read(ledger)
    assert len(locked) == len({x[0] for x in locked}) == 3000
    common = dict(engine=area["engine"], bank=area["holdout_bank_sha256"],
                  seed_manifest=panel["seeds_sha256"], precision=panel["inference"])
    old = load(args.baseline, dict(common, policy_sha256=base["policy"]["sha256"]), locked)
    assert all(r["rank"] == x[3] for r, x in zip(old, locked, strict=True))
    new = load(args.candidate, dict(common, policy_sha256=args.policy_sha256), locked)
    cards = read(args.project / "crates/taverngym/data/cards-37.2.json")["cards"]
    canonical = canonical_catalog(cards)
    points = np.array(panel["score_weights"])
    result = {}
    for name, group in (("all", old), ("with_mech", [r for r in old if r["lobby"] & 16]),
                        ("without_mech", [r for r in old if not r["lobby"] & 16])):
        chosen = {r["seed"] for r in group}
        comp = [r for r in new if r["seed"] in chosen]
        changes = defaultdict(list)
        for r, c in zip(group, comp, strict=True):
            changes[r["lobby"]].append(points[c["rank"]-1] - points[r["rank"]-1])
        blocks = list(changes.values())
        count = np.array([len(b) for b in blocks])
        sums = np.array([sum(b) for b in blocks])
        idx = np.random.default_rng(3728941).integers(len(blocks), size=(6000, len(blocks)))
        intervals = np.quantile(sums[idx].sum(1)/count[idx].sum(1), [.025, .975])
        result[name] = dict(baseline=summarize(group, points, cards, canonical, classify),
                            candidate=summarize(comp, points, cards, canonical, classify),
                            delta=float(sums.sum()/count.sum()), ci95=intervals.tolist())
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "baseline", "candidate", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--policy-sha256", required=True)
    main(parser.parse_args())

