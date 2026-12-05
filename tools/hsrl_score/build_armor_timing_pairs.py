"""Make same-board armor counterfactuals from unmodified, complete recruit trajectories."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import taverngym as tg
from fit_shield_order import held_out
from fixture_entities import allocate_entity
from unified_economy_data import (
    ACTIONS,
    CARDS,
    END,
    cid,
    effect_signature,
    game,
    obs,
    player,
    shop_signature,
)


def matched_pair(state, seat, seed, turn, midturn):
    p = state["players"][seat]
    size = len(p["hand"])
    if p["pending"] or size >= (6 if midturn else 8) or (not midturn and p["gold"]):
        return None
    if any(cid(item) == CARDS["armor"] for item in p["hand"]):
        return None
    slot = (seed + turn) % (size + 1) if midturn else size
    item = {
        "hid": allocate_entity(state),
        "item": {"Spell": {"card": CARDS["armor"], "data": 0}},
        "locked": 0,
        "link": 0,
        "group": 0,
        "group_left": 0,
        "temporary": False,
        "src": 0,
        "combined": False,
        "held": False,
        "held_gold": 0,
    }
    p["hand"].insert(slot, item)
    action = ACTIONS[f"Play {{ hand: {slot}, pos: 0 }}"]
    observations = []
    for amount in ((seed + turn) % 5, (6, 7, 9, 10, 12, 16)[(seed + turn) % 6]):
        p["armor"] = amount
        trial = game(state)
        x = obs(trial, seat)
        if not x[2][action] or not x[2][END]:
            return None
        trial.step(seat, action)
        after = player(trial, seat)
        if (
            after["armor"] != 5
            or p["gold"] != after["gold"]
            or after["hand"] != p["hand"][:slot] + p["hand"][slot + 1 :]
            or effect_signature(dict(p, armor=5)) != effect_signature(after)
            or shop_signature(p) != shop_signature(after)
        ):
            return None
        observations.append(x)
    low, high = observations
    differing = np.flatnonzero(low[0] != high[0])
    if (
        len(differing) != 1
        or not np.array_equal(low[1], high[1])
        or not np.array_equal(low[2], high[2])
    ):
        raise ValueError("Armor intervention changed other model inputs")
    return low[0], high[0], low[1], low[2], seed, held_out(seed), action, int(differing[0])


def examples(root):
    replay = json.loads((root / "result.json").read_bytes())
    if replay["engine"] != tg.build_info()["source_hash"]:
        raise ValueError(f"Incompatible simulator for {root}")
    with gzip.open(root / "snapshots.jsonl.gz", "rt") as stream:
        for line in stream:
            turn = json.loads(line)
            seed, t, seat = turn["seed"], turn["turn"], turn["seat"]
            moves = replay["tails"][f"{seed}-{t}"]
            if not 5 <= t <= 14 or moves[-1] != END:
                continue
            # Midturn positives express 'cast versus ending', allowing better immediate plays.
            at = {len(moves) - 1: False}
            if not held_out(seed):
                at.setdefault((seed * 31 + t * 7) % len(moves), True)
            sim = game(turn["state"])
            for index, action in enumerate(moves):
                if index in at:
                    pair = matched_pair(json.loads(sim.state_json()), seat, seed, t, at[index])
                    if pair is not None:
                        yield pair
                if action != END:
                    if not sim.legal_mask(seat)[action]:
                        raise ValueError(f"Invalid recorded action at {seed}/{t}/{index}")
                    sim.step(seat, action)


def build(sources, output):
    receipt = output.with_suffix(".json")
    if output.exists() or receipt.exists():
        raise FileExistsError(output)
    rows = [row for source in sources for row in examples(source)]
    seen = set()
    retained = []
    for row in sorted(rows, key=lambda v: v[5]):
        h = hashlib.sha256(row[0].tobytes() + row[2].tobytes() + row[3].tobytes()).digest()
        if h not in seen:
            retained.append(row)
            seen.add(h)
    if not retained or len({r[5] for r in retained}) != 2:
        raise ValueError("Both original-game splits must contain verified examples")
    keys = ("x", "xh", "c", "m", "seed", "held", "act", "feature")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **dict(zip(keys, map(np.stack, zip(*retained)), strict=True)))
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {
        "sha256": digest,
        "rows": len(retained),
        "development": sum(r[5] for r in retained),
        "games": len({r[4] for r in retained}),
        "engine": tg.build_info()["source_hash"],
        "sources": [json.loads((s / "result.json").read_bytes())["sha256"] for s in sources],
    }
    receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    print(build(args.sources, args.output))
