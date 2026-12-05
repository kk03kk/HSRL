"""Compare opponent-power distributions on later, disjoint real matches.

Each forecast uses only the turn and optional open tribes. CRPS uses log(1+power)
so extreme late stat totals do not determine the comparison.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def forecast(powers, weights=None):
    values = np.log1p(np.asarray(powers, dtype=float))
    weights = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=float)
    if not len(values) or np.any(values < 0) or np.any(weights <= 0):
        raise ValueError("Expected a nonempty distribution with positive weights")
    order = np.argsort(values)
    values, weights = values[order], weights[order] / weights.sum()
    half_distance = np.dot(weights * values, 2 * weights.cumsum() - weights - 1)
    return values, weights, half_distance


def score(prediction, observation):
    values, weights, half_distance = prediction
    return float(np.dot(weights, np.abs(values - np.log1p(observation))) - half_distance)


def compare(history, future, inventory):
    if {r["origin"] for r in history} & {r["origin"] for r in future}:
        raise ValueError("Repeated original game across calibration and evaluation")
    earlier = defaultdict(list)
    for r in history:
        earlier[r["turn"]].append(r)
    by_band = defaultdict(lambda: defaultdict(list))
    by_turn = {}
    for turn in range(1, 15):
        source = earlier[turn]
        human = np.array([r["power"] for r in source])
        bank = np.array(sorted(e["power"] for e in inventory[str(turn)]["provenance"]))
        quarter = len(bank) // 4
        models = dict(bank=forecast(bank), narrower_bank=forecast(bank[quarter:-quarter]),
                      historical_opponents=forecast(human))
        conditioned = {}
        for mech in (False, True):
            group = [r["power"] for r in source if bool(r["lobby"] & 16) == mech]
            # Thirty pooled observations shrink sparse tribe groups toward the common curve.
            conditioned[mech] = forecast([*group, *human], [1] * len(group) + [30 / len(human)] * len(human))
        held = [r for r in future if r["turn"] == turn]
        if not held:
            continue
        band = "T1-6" if turn <= 6 else "T7-10" if turn <= 10 else "T11-14"
        for row in held:
            predictions = dict(**models, mech_conditioned=conditioned[bool(row["lobby"] & 16)])
            scores = [score(p, row["power"]) for p in predictions.values()]
            by_band[band][row["origin"]].append(scores)
        by_turn[turn] = dict(n=len(held), bank_median=float(np.median(bank)),
                             future_median=float(np.median([r["power"] for r in held])),
                             fraction_below_bank=float(np.mean([r["power"] < bank[0] for r in held])),
                             fraction_above_bank=float(np.mean([r["power"] > bank[-1] for r in held])))
    result = {}
    for band, games in by_band.items():
        means = np.stack([np.mean(rows, axis=0) for rows in games.values()])
        rng = np.random.default_rng(3728099)
        samples = means[rng.integers(len(means), size=(5000, len(means)))].mean(axis=1)
        result[band] = dict(games=len(means), boards=sum(map(len, games.values())), models={
            name: dict(crps=float(means[:, i].mean()), delta_vs_bank=float((means[:, i] - means[:, 0]).mean()),
                       ci95=np.quantile(samples[:, i] - samples[:, 0], [.025,.975]).tolist())
            for i, name in enumerate((*models, "mech_conditioned"))})
        result[band]["mech_minus_pooled_ci95"] = np.quantile(samples[:, 3] - samples[:, 2], [.025,.975]).tolist()
    return dict(bands=result, turns=by_turn)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("history", "future", "manifest", "output"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    history, future, manifest = [json.loads(p.read_bytes()) for p in (args.history, args.future, args.manifest)]
    report = compare(history, future, manifest["splits"]["holdout"]["turns"])
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)
