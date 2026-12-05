"""Construct economy preferences from simulator-verified resource outcomes."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

import numpy as np
import taverngym as tg

from unified_economy import CARD_IDS


NAMES = [tg.action_name(i) for i in range(tg.N_ACTIONS)]
ACTIONS = {name: i for i, name in enumerate(NAMES)}
END = ACTIONS["EndTurn"]
REFRESH = ACTIONS["Refresh"]
RE_PLAY = re.compile(r"Play \{ hand: (\d+), pos: (\d+) \}")
RE_BUY = re.compile(r"Buy\((\d+)\)")
CATALOG = {row["cid"]: row for row in json.loads(tg.catalog_json())}
CARD_INDEX = {row['id']: cid for cid, row in CATALOG.items()}
CARDS = {key: next(k for k, row in CATALOG.items() if row["id"] == card) for key, card in CARD_IDS.items()}
TAGS = ("armor_buy", "armor_play", "coin_waste", "coin_purchase", "refresh", "apple",
        "brann", "opening", "control", "followup_buy")
WATCH = {
    "armor_context", "coin_context", "apple_context", "brann_context", "refresh_context",
    "opening_control", "high_armor_cast", "high_armor_buy", "zero_coin", "apple", "brann",
    "zero_free_refresh", "head_flip",
}
TEN = {55, 267, 633, 508, 2362, 551, 711, 2031, 216, 1024}


def game(state):
    return tg.Game.from_json(json.dumps(state, separators=(",", ":")))


def player(g, seat):
    return json.loads(g.state_json())["players"][seat]


def obs(g, seat):
    features, cards = g.observe(seat)
    return tuple(np.frombuffer(v, dtype=d).copy() for v, d in (
        (features, "<f4"), (cards, "<i4"), (g.legal_mask(seat), "u1"),
    ))


def cid(item):
    return next(iter(item["item"].values()))["card"] & 65535 if item.get("item") else -1


def state_steps(trace, row):
    for entry in trace[row["step"]:]:
        if entry["turn"] != row["turn"]:
            break
        yield entry
        if entry["action"] == "EndTurn":
            break


def apply(g, seat, action):
    if not g.legal_mask(seat)[action]:
        raise ValueError(f"illegal replay action {NAMES[action]}")
    g.step(seat, action)


def effect_signature(p, *, ignore_brann=False):
    keys = (
        "health", "armor", "tier", "upgrade_timer", "powers", "effects", "timewarp_effects", "scheduled",
        "quests", "rewards", "pending", "owed", "discover_targets", "fodder_queue", "hand_queue", "deity",
        "gold_next_turn", "max_gold_bonus", "chronum_saved", "counters",
    )
    fields = [p.get(k) for k in keys]
    data = p.get("turn_data", [])
    if isinstance(data, dict):
        data = list(data.items())
    if ignore_brann:
        data = [entry for entry in data if str(entry[0]) != str(CARDS["brann"])]
    fields.append(data)
    stats = p["stats"]
    fields.append(tuple(stats.get(k) for k in (
        "spell_atk", "spell_hp", "gem_atk", "gem_hp", "tavern_atk", "tavern_hp",
        "battlecries_triggered", "beast_bonus_atk", "beast_bonus_hp",
    )))
    # A skipped purchase can shift new entity IDs without changing battle effects.
    fields.append([{k: v for k, v in m.items() if k != "eid"} for m in p["board"]])
    return fields


def shop_signature(p):
    return [(cid(s), s.get("price"), s.get("frozen"),
             tuple(s.get("item", {}).get("Minion", {}).get(k) for k in ("atk", "hp", "kw")))
            for s in p["shop"] if s.get("item")]


def move_id(entry, g, seat):
    name = entry["action"]
    action = ACTIONS[name]
    match = RE_PLAY.fullmatch(name)
    expected = entry.get("card")
    if match and expected:
        index, pos = map(int, match.groups())
        hand = player(g, seat)["hand"]
        if index >= len(hand) or CATALOG.get(cid(hand[index]), {}).get("id") != expected:
            options = [i for i, h in enumerate(hand) if CATALOG.get(cid(h), {}).get("id") == expected]
            if len(options) != 1:
                raise ValueError("ambiguous hand replay")
            action = ACTIONS[f"Play {{ hand: {options[0]}, pos: {pos} }}"]
    return action


def naturally_dominated(row, trace, g, p, current, card):
    seat, turn = row["seat"], row["turn"]
    names = [entry["action"] for entry in trace]
    if names[-1:] != ["EndTurn"] or len(p["hand"]) >= 10:
        return None
    recipe = None
    if card == CARDS["armor"] and p["armor"] >= 5:
        if RE_PLAY.fullmatch(row["act"]):
            recipe = "armor_play", {0}
        elif len(trace) >= 3 and trace[1].get("card") == CARD_IDS["armor"] and RE_PLAY.fullmatch(names[1]):
            recipe = "armor_buy", {0, 1}
    elif card == CARDS["coin"] and RE_PLAY.fullmatch(row["act"]) and turn <= 4 and p["gold"] == 0:
        if set(names[1:-1]) <= {"Refresh"}:
            recipe = "coin_waste", set(range(len(names) - 1))
    elif current == REFRESH and turn <= 4 and p["gold"] == 0 and p["free_refreshes"]:
        if set(names[:-1]) == {"Refresh"}:
            recipe = "refresh", set(range(len(names) - 1))
    elif card == CARDS["apple"] and RE_PLAY.fullmatch(row["act"]):
        # No target was bought, and the buffed shop wasn't kept.
        if not any(RE_BUY.fullmatch(a) for a in names[1:-1]) and not trace[-1].get("frozen"):
            recipe = "apple", {0}
    elif card == CARDS["brann"] and RE_PLAY.fullmatch(row["act"]):
        recipe = "brann", {0}
    if recipe is None:
        return None
    kind, skipped = recipe
    try:
        actual = g
        kept = game(row["state"])
        for i, entry in enumerate(trace[:-1]):
            apply(actual, seat, ACTIONS[entry["action"]])
            if i not in skipped:
                apply(kept, seat, move_id(entry, kept, seat))
        a, b = player(actual, seat), player(kept, seat)
        if not actual.legal_mask(seat)[END] or not kept.legal_mask(seat)[END]:
            return None
        if kind == "brann" and a["stats"]["battlecries_triggered"] != p["stats"]["battlecries_triggered"]:
            return None
        # Armor is the benefit being measured for this lesson. Require the
        # alternative to keep at least as much, then match other effects.
        comparable = a
        if kind in {"armor_play", "armor_buy"}:
            if b["armor"] < a["armor"]:
                return None
            comparable = dict(a, armor=b["armor"])
        if effect_signature(comparable, ignore_brann=kind == "brann") != effect_signature(b, ignore_brann=kind == "brann"):
            return None
        if any(s.get("frozen") for s in a["shop"] + b["shop"]) and shop_signature(a) != shop_signature(b):
            return None
        if a["gold"] > b["gold"] or a["free_refreshes"] > b["free_refreshes"]:
            return None
        if kind in {"armor_play", "apple", "brann", "coin_waste"} and len(b["hand"]) <= len(a["hand"]):
            return None
        if kind == "armor_buy" and b["gold"] - a["gold"] < 1:
            return None
        if kind == "refresh" and b["free_refreshes"] <= a["free_refreshes"]:
            return None
        kept_head = next(i for i in range(len(names)) if i not in skipped)
        better = move_id(trace[kept_head], game(row["state"]), seat)
        return kind, better
    except (TypeError, ValueError, KeyError):
        return None


def purchase_route(state, seat, action, prior):
    coin = game(state)
    apply(coin, seat, action)
    who = player(coin, seat)
    after = coin.legal_mask(seat)
    if who["pending"]:
        return None
    board_cards = [z["card"] & 65535 for z in who["board"]]
    for index, entry in enumerate(who["shop"]):
        name = f"Buy({index})"
        if not entry.get("item") or "Minion" not in entry["item"] or name not in ACTIONS:
            continue
        purchase = ACTIONS[name]
        if prior[purchase] or not after[purchase]:
            continue
        is_pair = cid(entry) in board_cards
        is_crew = cid(entry) == CARDS["crew"] and who["gold"] == 2
        if not (is_pair or is_crew) or len(who["board"]) >= 7:
            continue
        observation = obs(coin, seat)
        apply(coin, seat, purchase)
        return observation, purchase
    return None


def enabled_purchase(state, seat, action, prior):
    return purchase_route(state, seat, action, prior) is not None


class Dataset:
    def __init__(self):
        self.records = []
        self.count = Counter()
        self.seen = set()
        self.scores = None

    def add(self, observation, seed, kind, bad=-1, preferred=-1, strength=1.0):
        x, c, mask = observation
        if (bad >= 0 and not mask[bad]) or (preferred >= 0 and not mask[preferred]):
            return
        if mask.sum() < 2 or (bad == preferred and bad >= 0):
            return
        key = (seed, kind, bad, preferred, x.tobytes(), c.tobytes())
        if key in self.seen:
            return
        self.seen.add(key)
        self.count[kind] += 1
        self.records.append((observation, seed, TAGS.index(kind), bad, preferred, strength, self.scores))

    def save(self, output):
        data = self.records
        # Split by original whole game, including synthetic siblings.
        block = [0 if (scheme % 11) < 8 else 1 for scheme in (int(r[1]) // 7 for r in data)]
        x, c, legal = (np.stack([r[0][k] for r in data]) for k in range(3))
        np.savez_compressed(output, x=x, c=c, legal=legal, split=np.array(block),
                            seed=np.array([r[1] for r in data], np.uint64),
                            kind=np.array([r[2] for r in data]), bad=np.array([r[3] for r in data]),
                            pref=np.array([r[4] for r in data]),
                            weight=np.array([r[5] for r in data], np.float32),
                            raw=np.stack([r[6][0] for r in data]), old=np.stack([r[6][1] for r in data]))
        return dict(Counter((TAGS[row[2]], split) for row, split in zip(data, block)))


def rows_at(source, count):
    for i in range(count):
        trace = source / f"action-trace-{i}.json.gz"
        snapshots = source / f"candidates-{i}.jsonl.gz"
        if not trace.is_file() or not snapshots.is_file():
            continue
        with gzip.open(trace, "rt", encoding="utf8") as stream:
            traces = json.load(stream)
        with gzip.open(snapshots, "rt", encoding="utf8") as stream:
            for line in stream:
                # Ignore other gameplay candidates before decoding the full snapshot.
                if not any('"' + name + '"' in line[:600] for name in WATCH):
                    continue
                row = json.loads(line)
                yield row, list(state_steps(traces[row["seed"]], row))


def collect(data, source, count, archive=False):
    for row, trace in rows_at(source, count):
        state, seat, seed = row["state"], row["seat"], int(row["seed"])
        if archive and seed % 10000 in TEN:
            continue
        p = state["players"][seat]
        turn = row["turn"]
        if state["phase"] != "Recruit" or not 1 <= turn or p["pending"]:
            continue
        move = ACTIONS[row["act"]]
        card = CARD_INDEX.get((row.get("card") or {}).get("id"), -1)
        g = game(state)
        observation = obs(g, seat)
        legal = observation[2]
        scores = np.full((2, tg.N_ACTIONS), -10000, dtype=np.float32)
        for recorded in row["scores"]:
            scores[:, ACTIONS[recorded["action"]]] = recorded["raw"], recorded["guided"]
        if not np.array_equal(legal.astype(bool), scores[0] != -10000):
            raise ValueError(f"snapshot legal mask changed for {seed}/{row['step']}")
        data.scores = scores
        dom = naturally_dominated(row, trace, g, p, move, card)
        if dom:
            kind, better = dom
            data.add(observation, seed, kind, move, better)
        elif seed % 3 != 0 or "opening_control" in row["tags"]:
            tag = "opening" if "opening_control" in row["tags"] else "control"
            # Positive opportunities and neutral states anchor scores to the incumbent.
            data.add(observation, seed, tag)

        if 2 <= turn <= 4 and p["gold"] in (1, 2):
            for slot, h in enumerate(p["hand"]):
                a = ACTIONS[f"Play {{ hand: {slot}, pos: 0 }}"]
                if cid(h) != CARDS["coin"] or not legal[a]:
                    continue
                if enabled_purchase(state, seat, a, legal):
                    data.add(observation, seed, "coin_purchase", preferred=a, strength=0.55)

    print(source.name, len(data.records), dict(data.count), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--development", type=Path)
    args = cli.parse_args()
    data = Dataset()
    collect(data, args.archive, 4, archive=True)
    if args.development:
        collect(data, args.development, 3)
    detail = data.save(args.output)
    print({f"{kind}:{part}": n for (kind, part), n in sorted(detail.items())}, flush=True)


if __name__ == "__main__":
    main()
