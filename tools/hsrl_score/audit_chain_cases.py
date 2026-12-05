"""Replay natural recruit traces and find engine-verified short improvements."""

import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import re

import taverngym as tg

from unified_economy_data import ACTIONS, END, NAMES, game, naturally_dominated, CATALOG


PLAY = re.compile(r"Play \{ hand: (\d+), pos: (\d+) \}")
BUY = re.compile(r"Buy\((\d+)\)")
MAGNETIZE = re.compile(r"Magnetize \{ hand: (\d+), board: (\d+) \}")
BOARD_STATS = ("atk", "hp", "max_hp", "peak_atk", "peak_hp")


def step(sim, seat, action):
    if not sim.legal_mask(seat)[action]:
        return None
    sim.step(seat, action)
    return json.loads(sim.state_json())


def context(state, seat, action):
    p = state["players"][seat]
    if (play := PLAY.fullmatch(NAMES[action])):
        slot, position = map(int, play.groups())
        return "hand", "hid", p["hand"][slot]["hid"], position
    if (buy := BUY.fullmatch(NAMES[action])):
        slot = int(buy[1])
        return "shop", "sid", p["shop"][slot]["sid"], None
    if (magnetize := MAGNETIZE.fullmatch(NAMES[action])):
        hand, board = map(int, magnetize.groups())
        return "hand", "hid", p["hand"][hand]["hid"], ("magnetize", p["board"][board]["eid"])
    return None


def by_entity(state, seat, ref):
    zone, key, entity, position = ref
    player = state["players"][seat]
    for slot, entry in enumerate(player[zone]):
        if entry[key] == entity:
            if isinstance(position, tuple):
                target = next((i for i, minion in enumerate(player["board"]) if minion["eid"] == position[1]), None)
                if target is None:
                    return None
                name = f"Magnetize {{ hand: {slot}, board: {target} }}"
            elif position is None:
                name = f"Buy({slot})"
            else:
                name = f"Play {{ hand: {slot}, pos: {position} }}"
            return ACTIONS.get(name)
    return None


def item_key(item):
    inner = next(iter(item.values()), None) if isinstance(item, dict) else None
    return inner["card"] & 65535 if isinstance(inner, dict) and "card" in inner else -1


def compact_entry(state, seat, action):
    p = state["players"][seat]
    ref = context(state, seat, action)
    card = -1
    if ref:
        zone, key, entity, _ = ref
        card = next(item_key(x["item"]) for x in p[zone] if x[key] == entity)
    return dict(action=NAMES[action], card=CATALOG.get(card, {}).get("id"), cid=card,
                frozen=any(slot["frozen"] for slot in p["shop"]))


def strict_gain(actual, alternate, seat, *, reverse=False):
    """Compare the full engine states, allowing only an ordered board's stats to differ."""
    if reverse:
        actual, alternate = alternate, actual
    p, q = actual["players"][seat], alternate["players"][seat]
    if p["pending"] or q["pending"] or len(p["board"]) != len(q["board"]):
        return None
    for key in set(actual) | set(alternate):
        if key not in ("players", "log") and actual.get(key) != alternate.get(key):
            return None
    if any(a != b for i, (a, b) in enumerate(zip(actual["players"], alternate["players"], strict=True)) if i != seat):
        return None
    for key in set(p) | set(q):
        if key in ("board", "counters"):
            continue
        if p.get(key) != q.get(key):
            return None
    # Engine counters are looked up by card ID; insertion order has no effect.
    old_counters, new_counters = p["counters"], q["counters"]
    if (len(dict(old_counters)) != len(old_counters) or len(dict(new_counters)) != len(new_counters)
            or dict(old_counters) != dict(new_counters)):
        return None
    delta = {}
    for left, right in zip(p["board"], q["board"], strict=True):
        if any(left.get(k) != right.get(k) for k in set(left) | set(right) if k not in BOARD_STATS):
            return None
        change = {key: right[key] - left[key] for key in BOARD_STATS}
        if min(change.values()) < 0:
            return None
        if change["atk"] or change["hp"]:
            delta[left["eid"]] = [change["atk"], change["hp"]]
    return delta or None


def swap_candidate(state, intermediate, seat, first, second):
    a = context(state, seat, first)
    b = context(intermediate, seat, second)
    if not a or not b or a[0] == b[0] == "shop":
        return None
    # Slot numbers are transient. Follow the same shop/hand entities after the reorder.
    new_first = by_entity(state, seat, b)
    if new_first is None:
        return None
    trial = game(state)
    crossed = step(trial, seat, new_first)
    if crossed is None or crossed["players"][seat]["pending"]:
        return None
    new_second = by_entity(crossed, seat, a)
    if new_second is None:
        return None
    alternate = step(trial, seat, new_second)
    if alternate is None:
        return None
    return [new_first, new_second], alternate


def evidence(snapshot, actions, protect=False, bidirectional=False):
    state, seat, turn = (snapshot[k] for k in ("state", "seat", "turn"))
    if state["phase"] != "Recruit" or state["turn"] != turn or not actions or actions[-1] != END:
        return [], "outside_recruit"
    original = game(state)
    frames, trace = [state], []
    for action in actions:
        if not original.legal_mask(seat)[action]:
            return [], "replay_illegal"
        trace.append(compact_entry(frames[-1], seat, action))
        if action != END:
            frames.append(step(original, seat, action))
    assert len(trace) == len(frames)
    records = []
    for i, action in enumerate(actions[:-1]):
        before = frames[i]
        p = before["players"][seat]
        if p["pending"] or before["phase"] != "Recruit":
            continue
        if i + 2 < len(actions):
            result = swap_candidate(before, frames[i + 1], seat, action, actions[i + 1])
            if result:
                crossed, alternate = result
                directions = (False, True) if bidirectional else (protect,)
                for reverse in directions:
                    delta = strict_gain(frames[i + 2], alternate, seat, reverse=reverse)
                    if not delta:
                        continue
                    route = crossed + actions[i+2:-1]
                    if actions[i + 2] != END:
                        trial = game(before)
                        for move in route:
                            alternative = step(trial, seat, move)
                            if alternative is None:
                                break
                        if alternative is None or not trial.legal_mask(seat)[END]:
                            continue
                        delta = strict_gain(frames[-1], alternative, seat, reverse=reverse)
                        if not delta:
                            continue
                    natural = actions[i:-1]
                    category = "protected_order" if reverse else "reorder_terminal_gain"
                    bad, good = (route, natural) if reverse else (natural, route)
                    records.append(dict(category=category, bad=bad, good=good, gain=delta,
                                        step=i, state=before, verified=True))
        if protect:
            continue
        card = trace[i]["cid"]
        if trace[i]["card"] not in {"BG28_500", "BG28_966", "BG28_810", "BGS_Treasures_030"} and NAMES[action] != "Refresh":
            continue
        case = dict(state=before, seat=seat, act=NAMES[action], turn=turn)
        if verdict := naturally_dominated(case, trace[i:], game(before), p, action, card):
            category, alternative = verdict
            # The legacy verifier proves current-turn effects. Its reduced signature leaves
            # persistent counters and future spell/refresh synergies for separate review.
            records.append(dict(category=category, bad=actions[i:], good=[alternative],
                                step=i, state=before, verified=False))
    return records, "replayed"


def main(args):
    trace = json.loads(args.trace.read_bytes())
    turns = {row["seed"]: row["moves"] for row in trace["games"]}
    counts = Counter()
    outputs = {False: args.output}
    if args.controls_output:
        assert not args.protect and args.controls_output != args.output
        outputs[True] = args.controls_output
    elif args.protect:
        outputs = {True: args.output}
    partial = {key: path.with_suffix(".partial") for key, path in outputs.items()}
    found = {key: Counter() for key in outputs}
    assert not any(path.exists() for path in outputs.values())
    with ExitStack() as stack:
        stream = stack.enter_context(gzip.open(args.snapshots, "rt", encoding="utf8"))
        writers = {key: stack.enter_context(gzip.open(path, "wt", encoding="utf8")) for key, path in partial.items()}
        for line in stream:
            snapshot = json.loads(line)
            seed, seat, turn = (snapshot[k] for k in ("seed", "seat", "turn"))
            if args.turns and not args.turns[0] <= turn <= args.turns[1]:
                counts["outside_turn_window"] += 1
                continue
            records, status = evidence(snapshot, turns[seed][str(turn)], protect=args.protect,
                                       bidirectional=args.controls_output is not None)
            counts[status] += 1
            for row in records:
                protected = row["category"] == "protected_order"
                found[protected][row["category"]] += 1
                writers[protected].write(json.dumps(dict(seed=seed, seat=seat, turn=turn, **row),
                                                    separators=(",", ":")) + "\n")
    for key, path in outputs.items():
        partial[key].replace(path)
        report = dict(iteration=trace["iteration"], split=trace["split"], counts=counts, categories=found[key])
        path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("snapshots", "trace", "output"):
        parser.add_argument(path, type=Path)
    parser.add_argument("--protect", action="store_true")
    parser.add_argument("--controls-output", type=Path)
    parser.add_argument("--turns", type=int, nargs=2, metavar=("FIRST", "LAST"))
    main(parser.parse_args())
