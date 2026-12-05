"""Build conditional refresh and Tavern apple lessons from complete recruitment trajectories."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import taverngym as tg
from audit_chain_cases import BOARD_STATS
from fit_shield_order import held_out
from fixture_entities import allocate_entity
from unified_economy_data import (
    ACTIONS,
    CARDS,
    END,
    NAMES,
    REFRESH,
    cid,
    effect_signature,
    game,
    obs,
    player,
    shop_signature,
)


def refresh_example(state, seat, turn, move, next_move):
    p = state["players"][seat]
    if turn > 4:
        return None
    productive = (
        move == REFRESH
        and p["gold"] >= 3
        and next_move is not None
        and NAMES[next_move].startswith("Buy(")
    )
    reserve = (
        move == END
        and p["gold"] == 0
        and not p["hand"]
        and len(p["board"]) <= 3
        and not any(slot["frozen"] for slot in p["shop"])
    )
    if not (productive or reserve):
        return None
    state = deepcopy(state)
    p = state["players"][seat]
    p["free_refreshes"] = 1
    sim = game(state)
    x = obs(sim, seat)
    if not x[2][REFRESH]:
        return None
    sim.step(seat, REFRESH)
    after = player(sim, seat)
    if after["free_refreshes"] or after["gold"] != p["gold"]:
        return None
    if productive and sim.legal_mask(seat)[next_move]:
        return x, "productive_refresh_control", -1, -1
    if (
        reserve
        and x[2][END]
        and sim.legal_mask(seat)[END]
        and after["hand"] == p["hand"]
        and effect_signature(p) == effect_signature(after)
    ):
        return x, "reserve_banked_refresh", END, REFRESH
    return None


def improved_purchase(first, second):
    if (
        first["gold"] != second["gold"]
        or first["board"] != second["board"]
        or effect_signature(first) != effect_signature(second)
        or shop_signature(first) != shop_signature(second)
    ):
        return False
    hand = deepcopy(first["hand"])
    other = second["hand"]
    if not hand or len(hand) != len(other):
        return False
    bought = hand[-1]["item"].get("Minion")
    reference = other[-1]["item"].get("Minion")
    if not bought or not reference:
        return False
    if (bought["atk"], bought["hp"]) == (reference["atk"], reference["hp"]):
        return False
    if any(bought.get(k, 0) < reference.get(k, 0) for k in BOARD_STATS):
        return False
    for stat in BOARD_STATS:
        if stat in bought:
            bought[stat] = reference[stat]
    return hand == other


def apple_example(state, seat, move, slot):
    if move != END and not NAMES[move].startswith("Buy("):
        return None
    state = deepcopy(state)
    p = state["players"][seat]
    if p["pending"] or len(p["hand"]) >= 6 or any(cid(h) == CARDS["apple"] for h in p["hand"]):
        return None
    item = {
        "hid": allocate_entity(state),
        "item": {"Spell": {"card": CARDS["apple"], "data": 0}},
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
    cast = ACTIONS[f"Play {{ hand: {slot}, pos: 0 }}"]
    sim = game(state)
    x = obs(sim, seat)
    if not x[2][cast] or not x[2][move]:
        return None
    sim.step(seat, cast)
    after = player(sim, seat)
    if (
        p["gold"] != after["gold"]
        or effect_signature(p) != effect_signature(after)
        or p["hand"][:slot] + p["hand"][slot + 1 :] != after["hand"]
        or not sim.legal_mask(seat)[move]
    ):
        return None
    if move == END:
        if p["gold"] == 0 and not any(s["frozen"] for s in p["shop"]):
            return x, "apple_unkept_terminal", END, cast
        return None
    offer = p["shop"][int(NAMES[move][4:-1])].get("item") or {}
    if "Minion" not in offer:
        return None
    sim.step(seat, move)
    other = game(state)
    other.step(seat, move)
    if not other.legal_mask(seat)[cast] or cid(player(other, seat)["hand"][slot]) != CARDS["apple"]:
        return None
    other.step(seat, cast)
    if improved_purchase(player(sim, seat), player(other, seat)):
        return x, "apple_before_purchase", cast, move
    return None


def examples(root, vary_slot):
    trace = json.loads((root / "result.json").read_bytes())
    if trace["engine"] != tg.build_info()["source_hash"]:
        raise ValueError(f"Simulator mismatch at {root}")
    with gzip.open(root / "snapshots.jsonl.gz", "rt") as stream:
        for line in stream:
            turn = json.loads(line)
            seed, t, seat = (turn[k] for k in ("seed", "turn", "seat"))
            moves = trace["tails"][f"{seed}-{t}"]
            if not 1 <= t <= 6 or moves[-1] != END:
                continue
            sim = game(turn["state"])
            found = set()
            for index, move in enumerate(moves):
                if not sim.legal_mask(seat)[move]:
                    raise ValueError(f"Invalid archived action at {seed}/{t}/{index}")
                if move in (END, REFRESH) or NAMES[move].startswith("Buy("):
                    state = json.loads(sim.state_json())
                    next_move = moves[index + 1] if index + 1 < len(moves) else None
                    item = refresh_example(state, seat, t, move, next_move)
                    if item and item[1] not in found:
                        found.add(item[1])
                        yield seed, item
                    n = len(state["players"][seat]["hand"])
                    slot = (seed + t + index) % (n + 1) if vary_slot else n
                    item = apple_example(state, seat, move, slot)
                    if item and item[1] not in found:
                        found.add(item[1])
                        yield seed, item
                if move != END:
                    sim.step(seat, move)


def build(sources, output, vary_slot):
    receipt = output.with_suffix(".json")
    if output.exists() or receipt.exists():
        raise FileExistsError(output)
    rows = []
    seen = set()
    for root in sources:
        for seed, (x, family, good, bad) in examples(root, vary_slot):
            h = hashlib.sha256(b"".join(a.tobytes() for a in x)).digest()
            key = h, family, good, bad
            if key not in seen and x[2].sum() >= 2:
                rows.append((*x, seed, family, good, bad, h))
                seen.add(key)
    train = {r[-1] for r in rows if not held_out(r[3])}
    rows = [r[:-1] for r in rows if not held_out(r[3]) or r[-1] not in train]
    if not rows:
        raise ValueError("No verified choices in source trajectories")
    data = dict(
        zip(
            ("x", "c", "m", "seed", "family", "good", "bad"), map(np.stack, zip(*rows)), strict=True
        )
    )
    split = data["held"] = np.array([held_out(s) for s in data["seed"]])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **data)
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {
        "sha256": digest,
        "vary_slot": vary_slot,
        "engine": tg.build_info()["source_hash"],
        "games": len(set(data["seed"])),
        "training": Counter(data["family"][~split].tolist()),
        "development": Counter(data["family"][split].tolist()),
    }
    receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument(
        "--vary-slot", action="store_true", help="Vary inserted hand position for a transfer check"
    )
    args = parser.parse_args()
    print(build(args.sources, args.output, args.vary_slot))
