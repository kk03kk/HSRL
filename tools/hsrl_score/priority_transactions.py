"""Permute whole recruitment transactions while keeping target and entity identity."""

import json

from audit_chain_cases import ACTIONS, NAMES, game
from audit_spell_timing import canonical, matched_action


def ordered_transactions(frames, moves, seat):
    """Return contiguous half-open intervals, including each action's selection menus."""
    transactions = []
    start = None
    for index in range(len(moves) - 1):
        if not frames[index]["players"][seat]["pending"]:
            start = index
        if start is not None and not frames[index + 1]["players"][seat]["pending"]:
            transactions.append((start, index + 1))
            start = None
    return transactions


def remap(original, current, seat, action):
    p, q = (v["players"][seat] for v in (original, current))
    name = NAMES[action]
    if name.startswith("Choose(") and p["pending"] and q["pending"]:
        left, right = p["pending"][-1], q["pending"][-1]
        if "Target" in left and "Target" in right:
            old, new = left["Target"], right["Target"]
            if old["cont"] != new["cont"] or p["pending"][:-1] != q["pending"][:-1]:
                return None
            target = old["options"][int(name[7:-1])]
            if new["options"].count(target) == 1:
                return ACTIONS.get(f"Choose({new['options'].index(target)})")
            return None
    return matched_action(original, current, seat, action)


def replay_order(frames, moves, seat, order):
    """Replay the named intervals in the given order from their earliest root."""
    state = frames[min(begin for begin, _ in order)]
    simulation = game(state)
    first = None
    for begin, end in order:
        for index in range(begin, end):
            action = remap(frames[index], state, seat, moves[index])
            if action is None or not simulation.legal_mask(seat)[action]:
                return None
            if first is None:
                first = action
            simulation.step(seat, action)
            state = json.loads(simulation.state_json())
    return first, state


def redundant_freeze(state, seat):
    """Certify identical shop, RNG and player state with one more action and freeze available."""
    first, direct = game(state), game(state)
    freeze, refresh = ACTIONS["Freeze"], ACTIONS["Refresh"]
    if not first.legal_mask(seat)[freeze] or not direct.legal_mask(seat)[refresh]:
        return False
    first.step(seat, freeze)
    if not first.legal_mask(seat)[refresh]:
        return False
    first.step(seat, refresh)
    direct.step(seat, refresh)
    actual, alternate = (json.loads(sim.state_json()) for sim in (first, direct))
    p, q = actual["players"][seat], alternate["players"][seat]
    for key in ("actions_this_turn", "freezes_this_turn"):
        if p[key] != q[key] + 1:
            return False
        q[key] = p[key]
    return canonical(actual) == canonical(alternate)
