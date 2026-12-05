"""Mine bidirectional, two-action spell-order labels from natural recruit states.

Each pair makes the same two transactions in both branches. Only strict gains
with matching entities, random state, gold, hand and every other player survive.
"""
from collections import Counter
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from audit_chain_cases import CATALOG, NAMES, by_entity, context, game, item_key, strict_gain
from audit_spell_timing import canonical, matched_action, play
from unified_economy_data import obs


def transact(root, seat, first, second, spell):
    sim = game(root)
    after = play(sim, seat, first)
    if after["players"][seat]["pending"]:
        return None
    if second == spell:
        # This spell has no target or insertion slot. Follow its exact hand entity.
        ref = context(root, seat, spell)
        move = by_entity(after, seat, ref)
    else:
        move = matched_action(root, after, seat, second)
    if move is None or not sim.legal_mask(seat)[move]:
        return None
    final = play(sim, seat, move)
    return None if final["players"][seat]["pending"] else final


def spell_and_alternatives(root, seat, ranked):
    spells, others, seen = [], [], set()
    player = root["players"][seat]
    for action in ranked:
        ref = context(root, seat, action)
        if ref:
            zone, field, entity, pos = ref
            entry = next(v for v in player[zone] if v[field] == entity)
            card = CATALOG.get(item_key(entry["item"]), {}).get("id")
            if card == "BG33_817" and zone == "hand":
                spells.append(action)
                continue
            if zone == "hand" and "Minion" not in entry["item"]:
                continue
            # The raw policy picks the tested placement for a given minion.
            # Magnetization has distinct recipient identities.
            key = (zone, entity, pos if isinstance(pos, tuple) else None)
        elif NAMES[action].startswith("Sell("):
            key = ("sell", action)
        else:
            continue
        if key not in seen:
            seen.add(key)
            others.append(action)
    return spells[:1], others


def mine(snapshot, counts):
    root, seat = snapshot["state"], snapshot["seat"]
    selected, alternatives = spell_and_alternatives(root, seat, snapshot["ranked"])
    pairs = []
    for spell in selected:
        for other in alternatives:
            first = transact(root, seat, spell, other, spell)
            late = transact(root, seat, other, spell, spell)
            if first is None or late is None:
                counts["infeasible"] += 1
            elif gain := strict_gain(first, late, seat):
                counts["later"] += 1
                pairs.append((other, spell, gain))
            elif gain := strict_gain(late, first, seat):
                counts["earlier"] += 1
                pairs.append((spell, other, gain))
            elif canonical(first) == canonical(late):
                counts["equal"] += 1
            else:
                counts["other_difference"] += 1
    return pairs


def export(source, dest):
    counts = Counter()
    observations, pairs = [], []
    with gzip.open(source, "rt") as stream:
        for line in stream:
            snap = json.loads(line)
            counts["roots"] += 1
            choices = mine(snap, counts)
            if not choices:
                continue
            index = len(observations)
            f, c, m = obs(game(snap["state"]), snap["seat"])
            observations.append((snap["seed"], snap["turn"], snap["ranked"][0], f, c, m))
            for good, bad, gain in choices:
                assert m[good] and m[bad]
                pairs.append((index, good, bad, sum(sum(v) for v in gain.values())))
    fields = ("seed", "turn", "original", "features", "cards", "mask")
    arrays = dict(zip(fields, map(np.stack, zip(*observations)), strict=True)) if observations else {}
    with dest.open("xb") as stream:
        np.savez_compressed(stream, **arrays, pairs=np.array(pairs, dtype=np.int64).reshape(-1, 4))
    print(json.dumps(dict(counts=counts, labeled_roots=len(observations), pairs=len(pairs),
                          games=len({x[0] for x in observations}))), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    export(args.source, args.output)
