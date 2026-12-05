"""Audit bankable rerolls and Tavern apple spells in complete natural recruitment turns."""

import gzip
import json
from collections import Counter

import numpy as np
from audit_chain_cases import compact_entry
from unified_economy_data import ACTIONS, CARDS, END, NAMES, REFRESH, game, naturally_dominated


def classify_suffix(state, seat, turn, moves, card):
    trial = game(state)
    entries = []
    for action in moves:
        current = json.loads(trial.state_json())
        entries.append(compact_entry(current, seat, action))
        if action != END:
            if not trial.legal_mask(seat)[action]:
                raise ValueError("Cannot reproduce the recorded suffix")
            trial.step(seat, action)
    move = moves[0]
    return naturally_dominated(
        {"state": state, "turn": turn, "seat": seat, "act": NAMES[move]},
        entries,
        game(state),
        state["players"][seat],
        move,
        card,
    )


def audit(directory, hand_cards):
    data = json.loads((directory / "result.json").read_bytes())
    counts = Counter()
    evidence = {}
    with gzip.open(directory / "snapshots.jsonl.gz", "rt") as stream:
        for line in stream:
            root = json.loads(line)
            turn, seat, seed = (root[k] for k in ("turn", "seat", "seed"))
            moves = data["tails"][f"{seed}-{turn}"]
            if moves[-1] != END:
                continue
            sim = game(root["state"])
            events = Counter()
            offered_apples = set()
            for i, move in enumerate(moves):
                mask = sim.legal_mask(seat)
                if not mask[move]:
                    raise ValueError(f"Invalid recorded action at {seed}/{turn}/{i}")
                features, cards = sim.observe(seat)
                hand = np.frombuffer(cards, "<i4")[hand_cards]
                free = turn <= 4 and np.frombuffer(features, "<f4")[14] > 0 and mask[REFRESH]
                slots = np.flatnonzero(hand == CARDS["apple"] + 1)
                if free or len(slots):
                    state = json.loads(sim.state_json())
                    player = state["players"][seat]
                    if free and player["gold"] == 0:
                        events["zero_gold_free_roll_available"] = 1
                        if (
                            move == REFRESH
                            and set(moves[i:-1]) == {REFRESH}
                            and classify_suffix(state, seat, turn, moves[i:], -1)
                        ):
                            events["unused_banked_roll_spent"] = 1
                    if (
                        free
                        and move == REFRESH
                        and i + 1 < len(moves)
                        and NAMES[moves[i + 1]].startswith("Buy(")
                    ):
                        events["free_roll_then_purchase"] += 1
                    for slot in slots:
                        cast = ACTIONS[f"Play {{ hand: {slot}, pos: 0 }}"]
                        if mask[cast]:
                            offered_apples.add(player["hand"][slot]["hid"])
                        if cast == move:
                            events["apple_cast"] += 1
                            if i + 1 < len(moves) and NAMES[moves[i + 1]].startswith("Buy("):
                                events["apple_then_purchase"] += 1
                            if not any(
                                NAMES[a].startswith("Buy(") for a in moves[i + 1 :]
                            ) and classify_suffix(state, seat, turn, moves[i:], CARDS["apple"]):
                                events["unconverted_apple_spent"] += 1
                if move != END:
                    sim.step(seat, move)
            events["apple_entity_turns_offered"] = len(offered_apples)
            counts.update(events)
            for kind in ("unused_banked_roll_spent", "unconverted_apple_spent"):
                if events[kind]:
                    evidence.setdefault(kind, []).append((seed, turn))
    return {
        "counts": dict(counts),
        "examples": evidence,
        "games": len(data["games"]),
        "policy_sha256": data["sha256"],
        "engine": data["engine"],
    }
