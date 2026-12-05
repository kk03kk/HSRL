"""Delay one untargeted spell through its own natural recruit trajectory.

Keep the other decisions, their entities and the RNG stream. Report exact
equivalences, strict terminal board gains in either direction, and unresolved
branches separately. Only positions before the original EndTurn are evaluated.
"""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
import re

from audit_chain_cases import ACTIONS, CATALOG, END, NAMES, by_entity, context, game, item_key, strict_gain


GROUPS = {
    "spendable_gold": {"BG28_810", "BG28_571", "BG33_815", "BG28_513", "BG36_303"},
    "future_gold": {"BG28_800", "BG28_805"},
    "free_refresh": {"BG28_827"},
    "board_buff": {"BG28_168", "BG28_169", "BG33_811", "BG33_812", "BG33_817", "BG34_272",
                   "BG34_990", "BG35_922", "BG35_951", "BG36_246"},
}
GROUP = {card: group for group, cards in GROUPS.items() for card in cards}
BOARD_ACTION = re.compile(r"(Sell|Activate)\((\d+)\)")


def zone_ids(player, zone):
    key = {"hand": "hid", "shop": "sid", "board": "eid"}[zone]
    return [m[key] for m in player[zone]]


def matched_action(before, after, seat, index):
    """Reject changed menus and changed cards, even if their slot is legal."""
    p, q = before["players"][seat], after["players"][seat]
    name = NAMES[index]
    if before["phase"] != after["phase"] or p["pending"] != q["pending"]:
        return None
    if ref := context(before, seat, index):
        zone, key, entity, pos = ref
        old = next(m for m in p[zone] if m[key] == entity)
        new = next((m for m in q[zone] if m[key] == entity), None)
        if not new or item_key(old["item"]) != item_key(new["item"]):
            return None
        if pos is not None and zone_ids(p, "board") != zone_ids(q, "board"):
            return None
        return by_entity(after, seat, ref)
    if m := BOARD_ACTION.fullmatch(name):
        old = p["board"][int(m[2])]
        for j, new in enumerate(q["board"]):
            if (new["eid"], new["card"]) == (old["eid"], old["card"]):
                return ACTIONS[f"{m[1]}({j})"]
        return None
    if name.startswith("Choose("):
        # Pending::Target stores the legal targets' EIDs. Discover/branch
        # menus store the options themselves. Equality above checks both.
        return index
    if name.startswith("HeroPower(") and p["powers"] != q["powers"]:
        return None
    return index if name in {"Refresh", "Freeze", "Upgrade", "DarkGift"} or name.startswith("HeroPower(") else None


def canonical(state):
    result = dict(state)
    result.pop("log", None)
    result["players"] = [dict(p, counters=sorted(p["counters"])) for p in state["players"]]
    return result


def play(sim, seat, action):
    sim.step(seat, action)
    return json.loads(sim.state_json())


def compare(before, after, seat):
    if canonical(before) == canonical(after):
        return "equal", {}
    if gain := strict_gain(before, after, seat):
        return "later_strict_gain", gain
    if gain := strict_gain(after, before, seat):
        return "earlier_strict_gain", gain
    return "other_state_difference", {}


def delayed(frames, moves, seat, start, stop_before=None):
    base = frames[start]
    sim = game(base)
    state = base
    crossed = 0
    blocker = None
    first_alternative = None
    for k in range(start + 1, len(moves) - 1):
        if k == stop_before:
            break
        alt = matched_action(frames[k], state, seat, moves[k])
        if alt is None or not sim.legal_mask(seat)[alt]:
            blocker = dict(action=NAMES[moves[k]], reason="identity_or_menu" if alt is None else "illegal",
                           gold=state["players"][seat]["gold"])
            break
        if first_alternative is None:
            first_alternative = alt
        state = play(sim, seat, alt)
        crossed += 1
    reached_end = crossed == len(moves) - start - 2
    result = dict(crossed=crossed, blocker=blocker, reached_end=reached_end)
    if reached_end:
        p = state["players"][seat]
        held = context(base, seat, moves[start])[2]
        result["could_hold_to_end"] = bool(sim.legal_mask(seat)[END] and not p["pending"]
                                           and held in zone_ids(p, "hand"))
        result["wallet_without_cast"] = p["gold"]
        result["board_unchanged_if_held"] = p["board"] == frames[-1]["players"][seat]["board"]
    if not crossed:
        return dict(result, relation="no_later_position")
    action = matched_action(base, state, seat, moves[start])
    # The delayed card is an untargeted spell. Its hand entity, card, pending
    # menu, and current legality are required; board insert position is unused.
    if action is None and not state["players"][seat]["pending"]:
        ref = context(base, seat, moves[start])
        slot = next((i for i, m in enumerate(state["players"][seat]["hand"]) if m["hid"] == ref[2]), None)
        original = next(m for m in base["players"][seat]["hand"] if m["hid"] == ref[2])
        if slot is not None and original["item"] == state["players"][seat]["hand"][slot]["item"]:
            action = by_entity(state, seat, ref)
    if action is None or not sim.legal_mask(seat)[action]:
        return dict(result, relation="cannot_cast_after_delay")
    state = play(sim, seat, action)
    for k in range(start + 1 + crossed, len(moves) - 1):
        action = matched_action(frames[k], state, seat, moves[k])
        if action is None or not sim.legal_mask(seat)[action]:
            return dict(result, relation="suffix_changed")
        state = play(sim, seat, action)
    if state["players"][seat]["pending"] or not sim.legal_mask(seat)[END]:
        return dict(result, relation="suffix_changed")
    relation, gain = compare(frames[-1], state, seat)
    if relation in ("later_strict_gain", "earlier_strict_gain"):
        pair = [first_alternative, moves[start]]
        if relation == "earlier_strict_gain":
            pair.reverse()
        assert all(game(base).legal_mask(seat)[a] for a in pair)
        result["preferred_first"], result["dispreferred_first"] = pair
    return dict(result, relation=relation, gain=gain)


def audit(snapshot, moves):
    seat, base = snapshot["seat"], snapshot["state"]
    if base["phase"] != "Recruit" or not moves or moves[-1] != END:
        return None
    frames, casts = [base], []
    sim = game(base)
    for k, action in enumerate(moves):
        if not sim.legal_mask(seat)[action]:
            return None
        if action == END:
            break
        state = frames[-1]
        p = state["players"][seat]
        ref = context(state, seat, action)
        if ref and ref[0] == "hand" and not p["pending"]:
            entry = next(m for m in p["hand"] if m["hid"] == ref[2])
            card = CATALOG.get(item_key(entry["item"]), {}).get("id")
            if "Spell" in entry["item"] and card in GROUP:
                casts.append((k, card, ref[2]))
        frames.append(play(sim, seat, action))
    records = []
    for k, card, entity in casts:
        if frames[k+1]["players"][seat]["pending"]:
            continue
        acquired = next(i for i in range(k+1) if entity in zone_ids(frames[i]["players"][seat], "hand"))
        result = delayed(frames, moves, seat, k)
        if card == "BG33_817":
            # A third copy can merge two shielded bodies before EndTurn.
            # Check the first intermediate board with maximal shield coverage.
            count_shields = [sum(bool(m["shield_hits"]) for m in f["players"][seat]["board"])
                             for f in frames[k:]]
            peak = count_shields.index(max(count_shields))
            if 1 < peak < len(count_shields) - 1 and count_shields[peak] > max(count_shields[0], count_shields[-1]):
                result["intermediate"] = delayed(frames, moves, seat, k, stop_before=k+peak)
        records.append(dict(seed=snapshot["seed"], seat=seat, turn=snapshot["turn"], step=k, card=card,
                            group=GROUP[card], gold=frames[k]["players"][seat]["gold"],
                            carried_at_turn_start=acquired==0, steps_since_acquisition=k-acquired,
                            later_actions=len(moves)-k-2, **result))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshots", "trace", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = json.loads(args.trace.read_bytes())
    moves = {r["seed"]: r["moves"] for r in data["games"]}
    counts = Counter()
    temp = args.output.with_suffix(".partial")
    with gzip.open(args.snapshots, "rt") as stream, gzip.open(temp, "wt") as writer:
        for line in stream:
            case = json.loads(line)
            rows = audit(case, moves[case["seed"]][str(case["turn"])])
            counts["excluded" if rows is None else "replayed"] += 1
            for row in rows or ():
                writer.write(json.dumps(row) + "\n")
                counts["cast"] += 1
    temp.replace(args.output)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
