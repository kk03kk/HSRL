"""Project unambiguous observed authorizations into B24 action coordinates.

The result supplies evidence, not a complete legality mask. UI placement,
multi-step targeting and exceptional menus need their own reviewed adapters.
"""

from collections import defaultdict
from dataclasses import dataclass

from legacy_protocol.model import Action, Kind, Phase


@dataclass(frozen=True)
class Intent:
    index: int
    action: Action
    placement: int | None = None


TARGETED_SPELLS = {"BG20_GEM": "any", "BG36_624": "any", "BG28_520": "any", "BG28_503": "any",
                   "BG35_912": "typed", "BG28_814": "friendly"}


def time_management_branches(observation, layout):
    """Project the two model branch slots from owned server options, without UI geometry."""
    if (observation.phase != Phase.RECRUIT or observation.mode != "GT_BATTLEGROUNDS"
            or not observation.ready or observation.options_pending or observation.local_player_id is None):
        return {}
    hand = position_map(observation.hand, layout["N_HAND"])
    branches = {card.entity_id: card for card in observation.branches}
    output = {}
    for card in observation.hand:
        if (card.card_id != "BG31_881" or card.controller != observation.local_player_id or card.zone != "HAND"
                or card.card_type not in ("SPELL", "BATTLEGROUND_SPELL")):
            continue
        actions = [action for action in observation.actions if action.kind == Kind.PLAY and action.source == card.entity_id]
        if (len(actions) != 2 or {action.sub_option_id for action in actions} != {0, 1}
                or len({action.option_id for action in actions}) != 1):
            continue
        actions.sort(key=lambda action: action.sub_option_id)
        candidates = []
        for action in actions:
            if (action.option_id is None or action.target is not None or action.position is not None
                    or action.interaction is None or not action.interaction.mandatory):
                break
            stages = action.interaction.stages
            if (len(stages) != 3 or tuple((stage.mode, stage.operation) for stage in stages)
                    != (("branch", "candidate"), ("branch", "candidate"), ("branch", "choose"))):
                break
            row = tuple(branches.get(stage.target) for stage in stages[:2])
            if (any(candidate is None or candidate.controller != observation.local_player_id
                    or candidate.zone != "SETASIDE" or candidate.tags.get("PARENT_CARD") != str(card.entity_id)
                    for candidate in row) or tuple(candidate.card_id for candidate in row) != ("BG31_881t", "BG31_881t2")
                    or stages[2].target != row[action.sub_option_id].entity_id):
                break
            candidates.append(Intent(layout["A_CHOOSE"] + action.sub_option_id, action))
        if len(candidates) == 2:
            output[layout["A_PLAY"] + hand[card.entity_id] * layout["N_POS"]] = tuple(candidates)
    return output


def targeted_spell(observation, action):
    """Identify one supported spell and its explicit server target."""
    if (action.kind != Kind.PLAY or action.target is None or action.option_id is None
            or action.sub_option_id is not None or action.interaction is not None or action.position is not None):
        return None
    source = next((card for card in observation.hand if card.entity_id == action.source), None)
    if (source is None or source.card_type not in ("SPELL", "BATTLEGROUND_SPELL")
            or source.controller != observation.local_player_id or source.zone != "HAND"):
        return None
    mode = TARGETED_SPELLS.get(source.card_id)
    rows = observation.board if mode == "friendly" else observation.board + observation.shop
    if mode and any(card.entity_id == action.target and card.card_type == "MINION" and card.zone == "PLAY"
                    for card in rows):
        return mode
    return None


def power_slots(observation):
    powers = [card for card in observation.controls if card.card_type == "HERO_POWER"]
    secondary = observation.hero.tags.get("ADDITIONAL_HERO_POWER_ENTITY_1") if observation.hero is not None else None
    if len(powers) == 1:
        if secondary in (None, "0", 0) and str(powers[0].tags.get("ADDITIONAL_HERO_POWER_INDEX", "0")) == "0":
            return {powers[0].entity_id: 0}
        return {}
    if len(powers) != 2 or secondary is None:
        return {}
    ids = {card.entity_id: int(str(card.entity_id) == str(secondary)) for card in powers}
    if set(ids.values()) != {0, 1}:
        return {}
    if any(str(card.tags.get("ADDITIONAL_HERO_POWER_INDEX", "0")) != str(ids[card.entity_id]) for card in powers):
        return {}
    return ids


def position_map(cards, capacity):
    ids = [card.entity_id for card in cards]
    if len(ids) > capacity or len(set(ids)) != len(ids):
        raise ValueError("Observed zone against B24 has missing or duplicate slot identity")
    if [card.position for card in cards] != list(range(1, len(cards) + 1)):
        raise ValueError("Observed zone does not establish exact occupied slots")
    return {entity: i for i, entity in enumerate(ids)}


def intents(observation, layout):
    if (observation.mode != "GT_BATTLEGROUNDS" or observation.options_pending
            or not observation.ready or observation.local_player_id is None or not observation.actions):
        return {}
    if observation.phase not in (Phase.CHOICE, Phase.RECRUIT):
        return {}
    board = position_map(observation.board, layout["N_BOARD"])
    hand = position_map(observation.hand, layout["N_HAND"])
    shop = position_map(observation.shop, layout["N_SHOP"])
    choices = position_map(observation.choices, layout["N_CHOICE"])
    hands = {card.entity_id: card for card in observation.hand}
    powers = power_slots(observation)
    index_by_kind = {
        Kind.REFRESH: layout["A_REFRESH"], Kind.FREEZE: layout["A_FREEZE"],
        Kind.UPGRADE: layout["A_UPGRADE"], Kind.END: layout["A_END"],
    }
    zones = {
        Kind.BUY: (shop, layout["A_BUY"]), Kind.SELL: (board, layout["A_SELL"]),
        Kind.ACTIVATE: (board, layout["A_ACTIVATE"]), Kind.HERO_POWER: (powers, layout["A_HERO_POWER"]),
    }
    claims = defaultdict(set)
    magnetic = set()
    for action in observation.actions:
        kind, source = action.kind, action.source
        if action.sub_option_id is not None:
            continue
        if observation.phase == Phase.CHOICE:
            if kind == Kind.CHOOSE and source in choices and action.target is None:
                context = observation.interaction
                if (context and context.choice_type != "MULLIGAN" and context.request_id == action.choice_id
                        and context.owner == observation.local_player_id):
                    claims[layout["A_CHOOSE"] + choices[source]].add((action, None))
            continue
        if action.target is None:
            if kind in index_by_kind and (kind != Kind.END or action.evidence == "verified_phase_wait"):
                claims[index_by_kind[kind]].add((action, None))
            elif kind in zones:
                slots, offset = zones[kind]
                if source in slots:
                    claims[offset + slots[source]].add((action, None))
            elif kind == Kind.PLAY and source in hand and action.interaction is None:
                card = hands[source]
                if card.card_type == "MINION" and len(board) < layout["N_BOARD"]:
                    placements = range(len(board) + 1)
                elif card.card_type in ("SPELL", "BATTLEGROUND_SPELL"):
                    placements = (0,)
                else:
                    continue
                if action.position is not None:
                    placements = tuple(position for position in placements if position + 1 == action.position)
                for position in placements:
                    slot = layout["A_PLAY"] + hand[source] * layout["N_POS"] + position
                    claims[slot].add((action, position))
        elif (kind == Kind.PLAY and source in hand and action.target in board
              and action.interaction and action.interaction.placement == "magnetize"):
            position = board[action.target]
            slot = layout["A_MAGNETIZE"] + hand[source] * layout["N_BOARD"] + position
            claims[slot].add((action, None))
            magnetic.add(layout["A_PLAY"] + hand[source] * layout["N_POS"] + position)

    return {slot: Intent(slot, *next(iter(candidates))) for slot, candidates in claims.items()
            if len(candidates) == 1 and slot not in magnetic}
