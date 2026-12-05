"""Compare alternative legal targets against the complete natural end-of-recruit state."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
from audit_chain_cases import END, NAMES, game, strict_gain
from unified_economy_data import obs


def finish(sim, seat, actions):
    for action in actions:
        if not sim.legal_mask(seat)[action]:
            return None
        sim.step(seat, action)
    if sim.legal_mask(seat)[END]:
        return json.loads(sim.state_json())
    return None


def audit(trace, snapshots, output, dataset=None):
    turns = {r["seed"]: r["moves"] for r in json.loads(trace.read_bytes())["games"]}
    counts = Counter()
    training = []
    with gzip.open(snapshots, "rt") as source, gzip.open(output, "xt", compresslevel=2) as dest:
        for line in source:
            snap = json.loads(line)
            seat, turn, seed = (snap[k] for k in ("seat", "turn", "seed"))
            actions = turns[seed][str(turn)]
            if actions[-1] != END:
                continue
            sim = game(snap["state"])
            cases = []
            for step, action in enumerate(actions[:-1]):
                legal = sim.legal_mask(seat)
                if not legal[action]:
                    raise ValueError(f"Illegal replay at {seed}/{turn}/{step}")
                if NAMES[action].startswith("Choose(") and sum(legal) > 1:
                    state = json.loads(sim.state_json())
                    menu = state["players"][seat]["pending"][-1]
                    if "Target" in menu:
                        alternatives = [i for i, ok in enumerate(legal) if ok and i != action
                                        and NAMES[i].startswith("Choose(")]
                        cases.append((step, state, alternatives))
                sim.step(seat, action)
            actual = finish(sim, seat, [])
            if actual is None:
                raise ValueError(f"Natural turn cannot end: {seed}/{turn}")
            for step, state, alternatives in cases:
                counts["positions"] += 1
                relations = Counter()
                good = []
                worse = []
                for alternative in alternatives:
                    other = finish(game(state), seat, [alternative, *actions[step+1:-1]])
                    if other is None:
                        relations["infeasible_suffix"] += 1
                        continue
                    gain = strict_gain(actual, other, seat)
                    if gain:
                        relations["strict_stat_gain"] += 1
                        good.append(dict(action=alternative, gain=gain))
                    elif strict_gain(other, actual, seat):
                        relations["strict_stat_loss"] += 1
                        worse.append(alternative)
                    else:
                        relations["unclassified_or_equal"] += 1
                counts.update(relations)
                counts["improvable_positions"] += bool(good)
                if dataset:
                    x, c, m = obs(game(state), seat)
                    preference = np.zeros(len(m), dtype=np.int8)
                    preference[[alt["action"] for alt in good]] = 1
                    preference[worse] = -1
                    training.append((seed, turn, step, actions[step], x, c, m, preference))
                if good:
                    dest.write(json.dumps(dict(seed=seed, seat=seat, turn=turn, step=step,
                                               action=actions[step], alternatives=good,
                                               suffix=actions[step+1:], state=state),
                                          separators=(",", ":")) + "\n")
    if dataset and training:
        names = ("seed", "turn", "step", "original", "features", "cards", "mask", "preference")
        with dataset.open("xb") as dst:
            np.savez_compressed(dst, **dict(zip(names, map(np.stack, zip(*training)), strict=True)))
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("trace", "snapshots", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--dataset", type=Path)
    audit(**vars(parser.parse_args()))
