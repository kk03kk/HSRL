"""Encode an evidenced public 37.2 view to the frozen B24 observation layout.

This is the 37.2 form of the archived HSAI public-view encoder. Provenance and
action legality belong to the producer. Missing values raise rather than
borrowing hidden state from a simulator or guessing that a value is zero.
"""

from __future__ import annotations

from functools import lru_cache
import numpy as np


RACES = ("BEAST", "DEMON", "DRAGON", "ELEMENTAL", "MECHANICAL", "MURLOC", "PIRATE", "QUILBOAR", "UNDEAD", "ABERRATION", "NAGA")
KEYWORDS = ("TAUNT", "DIVINE_SHIELD", "WINDFURY", "REBORN", "VENOMOUS", "POISONOUS", "STEALTH", "MAGNETIC", "MEGA_WINDFURY", "CLEAVE", "IMMUNE", "IMMUNE_ATTACKING", "RESILIENT")
# In native order. Each value comes from a public fact before normalization.
GLOBAL = (
    ("turn", 20), ("hero_select", 1), ("game_over", 1), ("alive_count", 8), ("alive", 1),
    ("health", 40), ("armor", 20), ("gold", 10), ("max_gold_bonus", 5), ("gold_next_turn", 5),
    ("tier", 6), ("upgrade_cost", 10), ("refresh_cost", 2), ("free_refreshes", 3),
    ("frozen", 1), ("power0_usable", 1), ("power0_price", 5), ("power0_uses", 5),
    ("power1_usable", 1), ("power1_price", 5), ("power1_uses", 5), ("can_dark_gift", 1),
    ("dark_gift_uses", 3), ("owned_trinkets", 2), ("deity_attack", 10), ("deity_health", 10),
    ("won_last", 1), ("lost_last", 1), ("spell_attack", 5), ("spell_health", 5),
    ("gem_attack", 5), ("gem_health", 5), ("board_size", 7), ("hand_size", 10), ("has_deity", 1),
    ("next_ghost", 1), ("tavern_attack", 10), ("tavern_health", 10),
    ("chronum", 4),
)
GLOBAL_SEASON = (("minions_bought_turn", 5), ("cards_discarded", 10), ("summoned_last_combat", 1))
MINION = (("attack", 10), ("health", 10), ("max_health", 10), ("tier", 6),
          ("golden", 1), ("attached", 3), ("shield_hits", 3))
ITEM = (("cost", 5), ("locked", 1), ("temporary", 1), ("combined", 1), ("frozen", 1), ("kept", 1), ("marked", 1))


def normalized(value, scale):
    return np.float32(value) / np.float32(scale)


def fields(row, layout):
    return [normalized(row[name], scale) for name, scale in layout]


def bits(values, options):
    declared = set(values)
    if declared.difference(options):
        raise ValueError(f"Unknown input symbols: {sorted(declared.difference(options))}")
    return [float(option in declared) for option in options]


@lru_cache(maxsize=1)
def native_width():
    from taverngym import OBS_FLOATS
    if OBS_FLOATS not in (3840, 4127, 4131, 4707):
        raise ValueError(f"Unsupported 37.2 model input width {OBS_FLOATS}")
    return OBS_FLOATS


def known(value, scale):
    return [0., 0.] if value is None else [1., normalized(value, scale)]


def minion(value, width=None):
    width = native_width() if width is None else width
    extra = width in (4127, 4131, 4707)
    if value is None:
        return [0.] * (42 if width == 4707 else 36 if extra else 34)
    return ([1.] + fields(value, MINION) + bits(value["keywords"], KEYWORDS) + bits(value["races"], RACES)
            + fields(value, (("mission_progress", 1), ("granted_summons", 3)))
            + (list(value.get("hammer_features", (0.,) * 6)) if width == 4707 else [])
            + (known(value.get("displayed_progress"), 10) if extra else []))


def item(value, width=None):
    width = native_width() if width is None else width
    extra = width in (4127, 4131, 4707)
    length = 55 if width == 4707 else 49 if extra else 45
    if value is None:
        return [0.] * length
    if value.get("card_only") is True:
        return [1.] + [0.] * (length - 1)
    is_minion = value["is_minion"]
    if not isinstance(is_minion, bool):
        raise ValueError("Item type is not evidenced")
    if is_minion:
        body = minion(value["minion"], width)
        if value["minion"] is None:
            raise ValueError("Minion item has no minion evidence")
    else:
        body = [1., normalized(value["spell_data"], 6), 0., 0., normalized(value["tier"], 6)] + [0.] * (37 if width == 4707 else 31 if extra else 29)
    price = value.get("purchase_resource")
    currency = known(price == "health" if price in ("health", "gold", "free") else None, 1)
    return ([1., float(is_minion)] + fields(value, ITEM) + body + fields(value, (("held_gold", 45), ("spell_bonus", 6)))
            + (currency if extra else []))


def slots(values, capacity):
    if len(values) > capacity:
        raise ValueError(f"{len(values)} entries exceed slot capacity {capacity}")
    return [*values, *([None] * (capacity - len(values)))]


def encode(view, vocabulary, width=None):
    """Return float and embedding inputs. The supplied view owns evidence and ordering."""
    if view.get("format") != "hsrl.live-public-view.37.2":
        raise ValueError("Unrecognized public observation version")
    if view["unknown"]:
        raise ValueError(f"Unverified public inputs: {', '.join(view['unknown'])}")

    def index(card_id):
        if card_id is None:
            return 0
        if card_id not in vocabulary:
            raise ValueError(f"Unknown model card {card_id}")
        return vocabulary[card_id]

    width = native_width() if width is None else width
    if width not in (3840, 4127, 4131, 4707):
        raise ValueError(f"Unsupported model input width {width}")
    state = view["global"]
    base_global = fields(state, GLOBAL)
    if width == 4131:
        base_global.insert(13, normalized(state.get("minion_cost", 3), 10))
        base_global.insert(36, normalized(state.get("hand_queue", 0), 16))
        base_global.insert(40, normalized(state.get("active_effects", 0), 10))
    features = base_global + bits(view["lobby_races"], RACES) + fields(state, GLOBAL_SEASON)
    if width in (4127, 4131, 4707):
        opening = bool(state["hero_select"])
        gold_spent = state.get("gold_spent_turn", 0 if opening else 0)
        beast = state.get("beast_bonus", (0, 0) if opening else (0, 0))
        if width == 4707:
            undead = state.get("undead_atk", 0)
            features.extend([float(undead > 0), normalized(undead, 10),
                             float(any(beast)), float(gold_spent > 0)])
        if width == 4131:
            features.extend([1., normalized(gold_spent, 10), 1., normalized(beast[0], 10), normalized(beast[1], 10)])
        else:
            features.extend([normalized(gold_spent, 10), normalized(beast[0], 10), normalized(beast[1], 10)])
    cards = [index(view[key]) for key in ("hero", "power0", "power1", "deity", "pending_source")]
    quests = slots(view["quests"], 3)
    rewards = slots(view["owned_rewards"], 3)
    for quest, reward in zip(quests, rewards, strict=True):
        if quest is None:
            features.extend((0., 0.))
            cards.extend((0, 0, index(reward)))
        else:
            features.extend((1., normalized(quest["progress"], max(1, quest["goal"]))))
            cards.extend((index(quest["card_id"]), index(quest["reward"]), index(reward)))
    pending = view["pending"]
    if type(pending) is not int or not 0 <= pending < 9:
        raise ValueError("Unknown pending choice category")
    features.extend(float(i == pending) for i in range(9))
    cards.extend(index(cid) for cid in slots(view["secrets"], 5))

    for key, length, encoder in (("board", 7, minion), ("hand", 16, item), ("shop", 8, item), ("choices", 16, item)):
        for row in slots(view[key], length):
            features.extend(encoder(row, width))
            cards.append(index(row["card_id"]) if row is not None else 0)
    cards.extend(index(cid) for cid in slots(view["trinkets"], 8))

    opponents = view["opponents"]
    if len(opponents) != 7:
        raise ValueError("Seven ordered opponent slots are required")
    for opponent in opponents:
        if state["hero_select"]:
            features.extend([1., float(opponent["alive"]), 1., 0., 1./6, 0., 0., 0., 0.])
            cards.append(0)
        else:
            features.extend([1., *fields(opponent, (("alive", 1), ("health", 40), ("armor", 20), ("tier", 6))),
                             len(opponent["seen_board"]) / 7., *fields(opponent, (("placement", 8), ("last", 1), ("next", 1)))])
            cards.append(index(opponent["hero"]))
        if width in (4127, 4131, 4707):
            features.extend(known(None if state["hero_select"] else opponent.get("encounter_age"), 10))
    for opponent in opponents:
        for row in slots(() if state["hero_select"] else opponent["seen_board"], 7):
            features.extend(minion(row, width))
            cards.append(index(row["card_id"]) if row is not None else 0)
    if width in (4127, 4707):
        features.extend(fields(view["action_budget"], (("remaining_actions", 1), ("remaining_freezes", 1), ("remaining_moves", 1))))
    else:
        features.extend(fields(view["action_budget"], (("used_fraction", 1), ("remaining_fraction", 1))))

    f = np.asarray(features, dtype=np.float32)
    c = np.asarray(cards, dtype=np.int32)
    if f.shape != (width,) or c.shape != (130,) or not np.isfinite(f).all():
        raise ValueError("Invalid 37.2 observation dimensions or values")
    return f, c
