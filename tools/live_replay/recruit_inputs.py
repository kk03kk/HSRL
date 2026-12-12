"""Join recruit facts without replacing observations or hiding gaps from B24."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cache
import json

import numpy as np

from controller import DecisionInputs
from geometry import FrameProof, current_frame
from legacy_protocol.model import Action, Kind, Phase
from model_actions import Intent, intents, position_map, power_slots, targeted_spell
from observation import GLOBAL, GLOBAL_SEASON, RACES, encode
from public_fields import recruit_fields
from public_opponents import public_opponent_facts
from recruit_cards import ITEM_FIELDS, MINION_FIELDS, card_facts, missing_fields, recruit_cards


GLOBAL_KEYS = {name for name, _ in (*GLOBAL, *GLOBAL_SEASON)}
SHARED_KEYS = ("lobby_races", "deity", "quests", "owned_rewards", "secrets", "trinkets")
OPPONENT_KEYS = ("hero", "alive", "health", "armor", "tier", "placement", "last", "next", "seen_board")
# Frozen callbacks that emit Pending::Discover. GENERAL is also used by quests,
# Timewarp purchases and other menus, so the protocol type alone is insufficient.
DISCOVER_SOURCES = frozenset((
    "TB_BaconShop_Triples_01", "TB_BaconShop_HP_101t2", "TB_BaconShop_HP_080", "TB_BaconShop_HP_047",
    "BG23_016", "BG24_715", "BG28_521", "BG28_GIL_836", "BG33_101", "BG34_330", "BGS_020", "PRE15_134513",
    "BG34_Treasure_301", "BG34_Treasure_606", "BG34_Treasure_625", "BG34_Treasure_937", "BG34_Treasure_953",
))


@dataclass(frozen=True)
class RecruitFacts:
    frame: FrameProof
    global_values: dict
    shared: dict
    zones: dict
    used_actions: int | None
    freeze_presses: int | None = None


@dataclass(frozen=True)
class DiscoverFacts:
    recruit: RecruitFacts
    choices: dict


def discover_source(state, observation, vocabulary, definitions):
    context = observation.interaction
    if (observation.phase != Phase.CHOICE or context is None or context.choice_type != "GENERAL"
            or context.protocol != "server_single" or context.owner != observation.local_player_id
            or context.request_id is None):
        return None
    source = state.entities.get(context.source_entity)
    source_index = vocabulary.get(source.card_id) if source is not None else None
    definition = definitions[source_index - 1] if source_index is not None else {}
    return source if (definition.get("normal") or definition.get("id")) in DISCOVER_SOURCES else None


@cache
def recruit_rules():
    from taverngym import hsrl_config_json
    return json.loads(hsrl_config_json())


def action_cap():
    cfg = recruit_rules()
    caps = cfg["turn_action_caps"]
    return min(caps[0], cfg["max_actions_per_turn"]) if caps else 100


def action_budget(used, freeze_presses=0):
    cfg = recruit_rules()
    cap = action_cap()
    freeze_cap = cfg.get("freeze_presses_per_turn", 1)
    rem_freezes = 1.0 if freeze_cap in (0, None) else float(max(0, freeze_cap - (freeze_presses or 0)))
    rem_moves = 0.0 if cfg.get("hsrl_actions", True) else 1.0
    return {
        "remaining_actions": np.float32(max(0, cap - used)) / np.float32(cap),
        "remaining_freezes": np.float32(rem_freezes),
        "remaining_moves": np.float32(rem_moves),
    }


def merge_fields(known, added, allowed, path):
    for key, value in added.items():
        if key not in allowed or value is None:
            raise ValueError(f"Invalid recruit evidence at {path}.{key}")
        if key in known:
            old = known[key]
            if isinstance(old, (tuple, list)) and isinstance(value, (tuple, list)):
                old, value = tuple(old), tuple(value)
            if old != value:
                raise ValueError(f"Recruit evidence contradicts the client at {path}.{key}")
        else:
            known[key] = value


def recruit_view(state, observation, layout, vocabulary, definitions, facts, *, combat_memory=None):
    global_values, _, _ = recruit_fields(state, observation)
    zones = recruit_cards(state, observation, layout, vocabulary, definitions)
    roster, lobby_values = public_opponent_facts(state, observation)
    global_values.update(lobby_values)
    if combat_memory is not None:
        for seat, values in combat_memory.model_facts(observation).items():
            merge_fields(roster[seat], values, (*OPPONENT_KEYS, "encounter_age"), f"opponents.player:{seat}")
    merge_fields(global_values, facts.global_values, GLOBAL_KEYS | {"gold_spent_turn", "beast_bonus", "undead_atk"}, "global")
    for zone, supplements in facts.zones.items():
        if zone not in zones or supplements.keys() - zones[zone].keys():
            raise ValueError(f"Supplementary {zone} evidence includes an entity outside the current zone")
        for eid, values in supplements.items():
            card = zones[zone][eid]
            path = f"{zone}.entity:{eid}"
            if zone == "board":
                merge_fields(card, values, (*MINION_FIELDS, "displayed_progress"), path)
            else:
                fields = {key: value for key, value in values.items() if key != "minion"}
                merge_fields(card, fields, (*ITEM_FIELDS, "spell_data", "purchase_resource"), path)
                if "minion" in values:
                    if not card["is_minion"]:
                        raise ValueError(f"Non-minion {path} has minion evidence")
                    merge_fields(card["minion"], values["minion"], (*MINION_FIELDS, "displayed_progress"), path + ".minion")
    if facts.shared.keys() - (set(SHARED_KEYS) | {"opponents"}):
        raise ValueError("Unknown recruit facts outside the encoded view")
    supplied = facts.shared.get("opponents")
    if supplied is not None:
        if len(supplied) != len(roster):
            raise ValueError("Supplementary opponent facts need seven seats in B24 order")
        for (seat, known), row in zip(roster.items(), supplied, strict=True):
            if ("hero" in known and "hero" in row and row["hero"] in vocabulary
                    and vocabulary.get(known["hero"]) == vocabulary[row["hero"]]):
                row = {**row, "hero": known["hero"]}
            merge_fields(known, row, (*OPPONENT_KEYS, "encounter_age"), f"opponents.player:{seat}")
    unknown = sorted("global." + key for key in GLOBAL_KEYS - global_values.keys())
    unknown.extend(missing_fields(zones))
    unknown.extend(key for key in SHARED_KEYS if key not in facts.shared)
    unknown.extend(f"opponents.player:{seat}.{key}" for seat, row in roster.items() for key in OPPONENT_KEYS if key not in row)
    if facts.used_actions is None:
        unknown.append("action_budget.used")
    elif type(facts.used_actions) is not int or facts.used_actions < 0:
        raise ValueError("Invalid recruit action count")
    if observation.hero is None:
        unknown.append("hero")
    powers = {card.entity_id: card.card_id for card in observation.controls if card.card_type == "HERO_POWER"}
    slots = power_slots(observation)
    if powers.keys() != slots.keys():
        unknown.append("hero_power_slots")
    powers_by_slot = {slot: powers[eid] for eid, slot in slots.items()}
    if unknown:
        raise ValueError("Unverified recruit inputs: " + ", ".join(unknown))
    races = facts.shared["lobby_races"]
    if len(races) != 5 or len(set(races)) != 5 or set(races).difference(RACES):
        raise ValueError("The current lobby must have five distinct known tribes")
    if bool(global_values["has_deity"]) != (facts.shared["deity"] is not None):
        raise ValueError("The recruit deity presence and card identity disagree")
    return {"format": "hsrl.live-public-view.37.2", "unknown": (), "global": global_values, **facts.shared,
            "opponents": tuple(roster.values()),
            "hero": observation.hero.card_id, "power0": powers_by_slot.get(0), "power1": powers_by_slot.get(1),
            "pending": 0, "pending_source": None, "choices": (),
            **{zone: tuple(cards.values()) for zone, cards in zones.items()},
            "action_budget": action_budget(facts.used_actions, facts.freeze_presses)}


def spell_target_followups(current, view, actions, layout, vocabulary, used, freeze_presses=0):
    if view["global"].get("hand_queue") or any(row["health"] <= 0 for row in view["board"]):
        raise ValueError("The spell target view needs settled recruitment")
    by_source = defaultdict(list)
    for action in actions:
        if not (mode := targeted_spell(current, action)):
            raise ValueError("A current recruit action has no complete model binding")
        by_source[action.source, mode].append(action)
    hand_positions = {card.entity_id: i for i, card in enumerate(current.hand)}
    shop_minions = [(card.entity_id, item["minion"])
                    for card, item in zip(current.shop, view["shop"], strict=True) if item["is_minion"]]
    board = list(zip((card.entity_id for card in current.board), view["board"], strict=True))
    followups = {}
    for (source, mode), candidates in by_source.items():
        targets = board if mode == "friendly" else board + shop_minions
        if mode == "typed":
            targets = [(eid, minion) for eid, minion in targets if minion["races"]]
        target_order = [eid for eid, _ in targets]
        by_target = {action.target: action for action in candidates}
        pos = hand_positions[source]
        if (len(candidates) != len(by_target) or by_target.keys() != set(target_order)
                or len({action.option_id for action in candidates}) != 1 or view["hand"][pos]["locked"]):
            raise ValueError("The spell target options do not match the visible minions")
        choices = tuple({"card_id": minion["card_id"], "is_minion": True, "cost": 0, "minion": minion,
                         "locked": 0, "temporary": False, "combined": False, "frozen": False, "kept": False,
                         "marked": False, "held_gold": 0, "spell_bonus": 0}
                        for _, minion in targets)
        pending = {**view, "pending": 4, "pending_source": current.hand[pos].card_id, "choices": choices,
                   "action_budget": action_budget(used + 1, freeze_presses)}
        features, cards = encode(pending, vocabulary)
        target_mask = np.zeros(layout["N_ACTIONS"], dtype=bool)
        target_bindings = {layout["A_CHOOSE"] + slot: Intent(layout["A_CHOOSE"] + slot, by_target[eid])
                           for slot, eid in enumerate(target_order)}
        target_mask[list(target_bindings)] = True
        play = layout["A_PLAY"] + pos * layout["N_POS"]
        followups[play] = DecisionInputs(current, features, cards, target_mask, target_bindings)
    return followups


def ordinary_inputs(state, observation, frame, facts, layout, vocabulary, definitions, *, foreground, now,
                    combat_memory=None):
    timer = frame.regions.get("control:recruit_timer")
    if (facts.frame is not frame or not current_frame(frame, observation, foreground=foreground, now=now)
            or frame.match_token is None or frame.log_position is None or frame.origin is None
            or timer is None or not timer.within(*frame.viewport) or observation.turn is None
            or observation.client_task_list is not None or observation.phase != Phase.RECRUIT
            or observation.choices or observation.interaction is not None):
        raise ValueError("Normal recruitment requires the current timer, log and evidence")
    view = recruit_view(state, observation, layout, vocabulary, definitions, facts, combat_memory=combat_memory)
    actions = tuple(action for action in observation.actions if action.kind not in (Kind.REORDER, Kind.CANCEL, Kind.END))
    cap = action_cap()
    if facts.used_actions < cap and not actions:
        raise ValueError("The complete ordinary recruit options have not arrived")
    if facts.used_actions < cap and recruit_rules().get("freeze_presses_per_turn") == 1 and any(
            a.kind == Kind.FREEZE for a in actions):
        if facts.freeze_presses is None and facts.used_actions:
            raise ValueError("Freeze quota requires the turn's verified button receipts")
        if facts.freeze_presses:
            actions = tuple(a for a in actions if a.kind != Kind.FREEZE)
    wait = Action(Kind.END, evidence="verified_phase_wait")
    selected = (wait,) if facts.used_actions >= cap else (*actions, wait)
    current = replace(observation, actions=selected)
    bindings = intents(current, layout)
    unbound = set(selected) - {intent.action for intent in bindings.values()}
    followups = spell_target_followups(current, view, unbound, layout, vocabulary, facts.used_actions, facts.freeze_presses) if unbound else {}
    if bindings.keys() & followups.keys():
        raise ValueError("A hand spell has conflicting direct and targeted authorizations")
    features, cards = encode(view, vocabulary)
    mask = np.zeros(layout["N_ACTIONS"], dtype=bool)
    mask[list(bindings.keys() | followups.keys())] = True
    return DecisionInputs(current, features, cards, mask, bindings, followups)


def discover_inputs(state, observation, frame, facts, layout, vocabulary, definitions, *, foreground, now,
                    combat_memory=None):
    context = observation.interaction
    if (facts.recruit.frame is not frame or not current_frame(frame, observation, foreground=foreground, now=now)
            or frame.match_token is None or frame.log_position is None or frame.origin is None
            or observation.phase != Phase.CHOICE or observation.turn is None or observation.client_task_list is not None
            or not observation.ready or observation.options_pending or context is None
            or context.choice_type != "GENERAL" or context.protocol != "server_single"
            or context.owner != observation.local_player_id or context.request_id is None
            or (context.min_select, context.max_select) != (1, 1)):
        raise ValueError("Discover requires a current owned single-choice request")
    source = discover_source(state, observation, vocabulary, definitions)
    if source is None:
        raise ValueError("Discover source has no verified B24 menu contract")
    positions = position_map(observation.choices, layout["N_CHOICE"])
    if (not positions or set(facts.choices) != positions.keys()
            or any((region := frame.regions.get(f"entity:{eid}")) is None or not region.within(*frame.viewport)
                   for eid in positions)):
        raise ValueError("Discover candidate entities and capture do not agree")
    bindings = intents(observation, layout)
    if (set(bindings) != {layout["A_CHOOSE"] + i for i in positions.values()}
            or len(observation.actions) != len(bindings)):
        raise ValueError("Discover does not have one server authorization per candidate")
    choices = {}
    for card in observation.choices:
        slot = vocabulary.get(card.card_id)
        if slot is None or definitions[slot - 1]["kind"] not in ("minion", "spell", "tavern_spell"):
            raise ValueError("Discover includes a card outside the verified vocabulary or item types")
        item = card_facts(card, definitions[slot - 1], "choice", None)
        item.update(locked=0, temporary=False, combined=False, frozen=False, marked=False, held_gold=0, spell_bonus=0)
        supplied = facts.choices[card.entity_id]
        if item["is_minion"]:
            merge_fields(item["minion"], supplied, (*MINION_FIELDS, "displayed_progress"), f"choices.entity:{card.entity_id}")
        else:
            merge_fields(item, supplied, ("spell_data",), f"choices.entity:{card.entity_id}")
        choices[card.entity_id] = item
    if missing := missing_fields({"choices": choices}):
        raise ValueError("Unverified Discover inputs: " + ", ".join(missing))
    view = recruit_view(state, observation, layout, vocabulary, definitions, facts.recruit, combat_memory=combat_memory)
    features, cards = encode({**view, "pending": 2, "pending_source": source.card_id,
                             "choices": tuple(choices.values())}, vocabulary)
    mask = np.zeros(layout["N_ACTIONS"], dtype=bool)
    mask[list(bindings)] = True
    return DecisionInputs(observation, features, cards, mask, bindings)
