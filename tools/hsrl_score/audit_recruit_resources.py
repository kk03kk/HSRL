"""Count resource use across complete natural recruit turns, with opportunity denominators."""

import gzip
import json
from collections import Counter

import numpy as np
from unified_economy_data import (
    ACTIONS,
    CARDS,
    END,
    NAMES,
    REFRESH,
    effect_signature,
    game,
    shop_signature,
)


def summarize(directory, hand_cards):
    trace = json.loads((directory / "result.json").read_bytes())
    counts = Counter()
    examples = {}
    with gzip.open(directory / "snapshots.jsonl.gz", "rt") as stream:
        for line in stream:
            root = json.loads(line)
            seed, turn, seat = (root[k] for k in ("seed", "turn", "seat"))
            moves = trace["tails"][f"{seed}-{turn}"]
            if moves[-1] != END:
                counts["incomplete"] += 1
                continue
            counts["turns"] += 1
            sim = game(root["state"])
            offered = set()
            used = set()
            for step, action in enumerate(moves):
                armor_slot = None
                mask = sim.legal_mask(seat)
                if not mask[action]:
                    raise ValueError(f"Illegal archived action at {seed}/{turn}/{step}")
                counts["freeze_actions"] += action == ACTIONS["Freeze"]
                if action == ACTIONS["Freeze"] and moves[step + 1 : step + 2] == [REFRESH]:
                    counts["freeze_then_refresh"] += 1
                _, c = sim.observe(seat)
                c = np.frombuffer(c, "<i4")[hand_cards]
                pockets = np.flatnonzero(
                    (c == CARDS["armor"] + 1) | ((turn <= 4) & (c == CARDS["coin"] + 1))
                )
                if len(pockets):
                    player = json.loads(sim.state_json())["players"][seat]
                    for slot in pockets:
                        move = ACTIONS[f"Play {{ hand: {slot}, pos: 0 }}"]
                        if not mask[move]:
                            continue
                        if c[slot] == CARDS["armor"] + 1:
                            tag = (
                                "high_armor"
                                if player["armor"] > 5
                                else "low_armor"
                                if player["armor"] < 5
                                else "equal_armor"
                            )
                        elif player["gold"] == 0:
                            tag = "early_zero_coin"
                        else:
                            continue
                        key = (tag, player["hand"][slot]["hid"])
                        offered.add(key)
                        if move == action:
                            used.add(key)
                            if tag == "high_armor":
                                armor_slot = slot
                            if tag == "early_zero_coin":
                                tail = [NAMES[a] for a in moves[step + 1 :]]
                                if tail in (
                                    ["Refresh", "EndTurn"],
                                    ["Refresh", "Freeze", "EndTurn"],
                                    ["EndTurn"],
                                ):
                                    counts["coin_blind_roll_or_unused"] += 1
                                    examples.setdefault(
                                        "coin_blind_roll_or_unused", (seed, turn, step, tail)
                                    )
                if action != END:
                    sim.step(seat, action)
                    if armor_slot is not None:
                        after = json.loads(sim.state_json())["players"][seat]
                        isolated = (
                            after["armor"] == 5
                            and after["gold"] == player["gold"]
                            and after["hand"]
                            == player["hand"][:armor_slot] + player["hand"][armor_slot + 1 :]
                            and shop_signature(player) == shop_signature(after)
                            and effect_signature(dict(player, armor=5)) == effect_signature(after)
                        )
                        field = (
                            "high_armor_cast_isolated"
                            if isolated
                            else "high_armor_cast_other_effects"
                        )
                        counts[field] += 1
                        examples.setdefault(
                            field, (seed, turn, step, player["armor"], after["armor"])
                        )
            for tag, _ in offered:
                counts[tag + "_opportunities"] += 1
            for tag, _ in used:
                counts[tag + "_uses"] += 1
    return {
        "model": trace["model"],
        "sha256": trace["sha256"],
        "games": len(trace["games"]),
        "counts": dict(counts),
        "examples": examples,
    }
