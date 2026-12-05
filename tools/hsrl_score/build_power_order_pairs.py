"""Certify Sanctify orders with the same targets and the same remainder of a recruit turn."""

import argparse
import gzip
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
from audit_chain_cases import strict_gain
from fixture_entities import allocate_entity
from priority_transactions import ordered_transactions, remap
from unified_economy_data import ACTIONS, CARD_INDEX, END, NAMES, cid, game, obs

SHIELD = CARD_INDEX["BG33_817"]
GEORGE = CARD_INDEX["TB_BaconShop_HP_010"]


def spell_state(state, seat, position):
    state = deepcopy(state)
    hand = state["players"][seat]["hand"]
    existing = next((i for i, h in enumerate(hand) if cid(h) == SHIELD), None)
    if existing is not None:
        return state, hand[existing]["hid"], True
    if len(hand) >= 9:
        return None
    hid = allocate_entity(state)
    hand.insert(
        position % (len(hand) + 1),
        {
            "hid": hid,
            "item": {"Spell": {"card": SHIELD, "data": 0}},
            "locked": 0,
            "link": 0,
            "group": 0,
            "group_left": 0,
            "temporary": False,
            "src": 0,
            "combined": False,
            "held": False,
            "held_gold": 0,
        },
    )
    return state, hid, False


def transition(state, seat, action):
    if action is None:
        return None
    sim = game(state)
    if not sim.legal_mask(seat)[action]:
        return None
    sim.step(seat, action)
    return json.loads(sim.state_json())


def spell_action(state, seat, hid):
    for i, h in enumerate(state["players"][seat]["hand"]):
        if h["hid"] == hid and cid(h) == SHIELD:
            return ACTIONS[f"Play {{ hand: {i}, pos: 0 }}"]
    return None


def replay(state, seat, frames, moves, left, right, skip_hid=None, original_limit=None):
    for i in range(left, right):
        p = frames[i]["players"][seat]
        # An inserted spell shifts later allocations by one. Only replay references
        # whose original entity exists on both branches with its original ID.
        if (
            original_limit is not None
            and frames[i]["next_eid"] > original_limit
            and NAMES[moves[i]] not in ("EndTurn", "Freeze", "Refresh", "Upgrade")
        ):
            return None
        if skip_hid is not None and NAMES[moves[i]].startswith("Play {"):
            ix = int(NAMES[moves[i]].split("hand: ")[1].split(",")[0])
            if p["hand"][ix]["hid"] == skip_hid:
                continue
        state = transition(state, seat, remap(frames[i], state, seat, moves[i]))
        if state is None:
            return None
    return state


def evidence(seat, frames, moves, left, right, salt):
    root = spell_state(frames[left], seat, salt)
    if not root:
        return None
    base, hid, natural = root
    cast = spell_action(base, seat, hid)
    action = remap(frames[left], base, seat, moves[left])
    x = obs(game(base), seat)
    if action is None or action == cast or not (x[2][cast] and x[2][action]):
        return None
    before = transition(base, seat, cast)
    limit = None if natural else frames[left]["next_eid"]
    other = replay(base, seat, frames, moves, left, right, original_limit=limit)
    if before is None or other is None:
        return None
    a = replay(before, seat, frames, moves, left, right, original_limit=limit)
    b = transition(other, seat, spell_action(other, seat, hid))
    if a is None or b is None or a["rng"] != base["rng"] or b["rng"] != base["rng"]:
        return None
    first, second = strict_gain(a, b, seat), strict_gain(b, a, seat)
    if not (first or second):
        return None
    skipped = hid if natural else None
    a = replay(a, seat, frames, moves, right, len(moves) - 1, skipped, limit)
    b = replay(b, seat, frames, moves, right, len(moves) - 1, skipped, limit)
    if a is None or b is None:
        return None
    gain = strict_gain(a, b, seat) if first else strict_gain(b, a, seat)
    if not gain or not all(game(s).legal_mask(seat)[END] for s in (a, b)):
        return None
    return x, (action, cast) if first else (cast, action), bool(first), natural, gain


def collect(source, dest, part, parts):
    if not 0 <= part < parts:
        raise ValueError("Invalid partition index")
    archive = json.loads((source / "result.json").read_bytes())
    counts, records, rows = Counter(), [], []
    with gzip.open(source / "snapshots.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            seed, turn, seat = (row[k] for k in ("seed", "turn", "seat"))
            if seed % parts != part:
                continue
            moves = archive["tails"][f"{seed}-{turn}"]
            if moves[-1] != END or len(moves) < 2:
                continue
            state = row["state"]
            george = any(p["card"] == GEORGE for p in state["players"][seat]["powers"])
            # Screen inexpensive action names before expanding the full native trace.
            selected = {
                i
                for i, a in enumerate(moves[:-1])
                if (george and NAMES[a].startswith("HeroPower("))
                or NAMES[a].startswith("Magnetize")
                or (seed + turn + i) % 13 == 0
                and NAMES[a].startswith(("Play {", "Sell(", "HeroPower("))
            }
            if not selected:
                continue
            sim = game(state)
            frames = [state]
            for a in moves[:-1]:
                sim.step(seat, a)
                frames.append(json.loads(sim.state_json()))
            for left, right in ordered_transactions(frames, moves, seat):
                if left not in selected or frames[left]["players"][seat]["pending"]:
                    continue
                kind = NAMES[moves[left]].split("(")[0].split(" {")[0]
                counts[kind] += 1
                r = evidence(seat, frames, moves, left, right, seed + turn + left)
                if not r:
                    continue
                x, (good, bad), other_first, natural, gain = r
                family = f"shield_{kind.lower()}_" + ("before" if other_first else "after")
                rows.append((*x, seed, good, bad, family))
                records.append(
                    {
                        "seed": seed,
                        "turn": turn,
                        "step": left,
                        "family": family,
                        "natural_spell": natural,
                        "gain": gain,
                        "good": good,
                        "bad": bad,
                    }
                )
    dest.mkdir(parents=True, exist_ok=True)
    output = dest / f"pairs-{part}"
    if rows:
        with output.with_suffix(".npz").open("xb") as f:
            np.savez_compressed(
                f,
                **dict(
                    zip(("x", "c", "m", "seed", "good", "bad", "family"), map(np.stack, zip(*rows)))
                ),
            )
    with output.with_suffix(".json").open("x") as f:
        json.dump(
            {
                "inspected": counts,
                "records": records,
                "policy": archive["sha256"],
                "engine": archive["engine"],
                "bank": archive["bank"],
            },
            f,
        )
    print(part, counts, Counter(r["family"] for r in records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    collect(args.source, args.output, args.part, args.parts)
