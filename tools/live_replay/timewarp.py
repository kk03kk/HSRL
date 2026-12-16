"""Produce B24 Timewarp input from matched, explicitly priced client offers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from legacy_protocol.model import Action, Kind, Phase
from legacy_protocol.power import integer
from legacy_protocol.verification import Status
from observation import encode

if TYPE_CHECKING:
    from geometry import FrameProof

# Raw client IDs of the market and the powers that open a priced visit.
MARKET_SOURCES = frozenset({"BG34_BlackMarket", "BG34_HERO_000p", "BG34_HERO_004p", "BG37_HERO_301p"})

@dataclass(frozen=True)
class Quote:
    source: int
    data: dict
    price: int
    authorized: Action | None


@dataclass(frozen=True)
class TimewarpOffer:
    game_id: str
    revision: int
    balance: int
    quotes: tuple[Quote, ...]
    leave: Action | None = None


def observed_timewarp_menu(state, observation):
    """Extract the 258741 Black Market protocol without inventing an exit option."""
    game = state.entities.get(state.game_entity)
    context = observation.interaction
    if (observation.mode != "GT_BATTLEGROUNDS" or observation.phase != Phase.CHOICE
            or observation.build not in ("258741", "37.2.0.258741", "260263", "37.2.2.260263",
                                         "260747", "37.2.2.260747") or state.build != observation.build
            or not observation.ready or observation.options_pending or context is None
            or context.choice_type != "GENERAL" or context.protocol != "server_single"
            or observation.local_player_id is None or context.owner != observation.local_player_id
            or context.request_id is None or game is None or game.tags.get("BACON_ALT_TAVERN_IN_PROGRESS") != "1"
            or observation.game_id != f"power-{state.generation}" or observation.revision != state.revision
            or observation.log_position != state.power_lines):
        return None
    source = state.entities.get(context.source_entity)
    if source is None or source.card_id not in MARKET_SOURCES or not observation.choices:
        return None
    player = state.entities.get(state.players.get(observation.local_player_id))
    if player is None:
        return None
    total = integer(player.tags.get("RESOURCES"))
    used = integer(player.tags.get("RESOURCES_USED", 0))
    visit = integer(game.tags.get("BACON_TIMES_VISITED_ALT_TAVERN"))
    if total is None or used is None or not 0 <= used <= total or visit is None or visit < 1:
        return None
    balance = total - used
    if observation.gold != balance:
        return None
    rows = []
    for card in observation.choices:
        cost = integer(card.tags.get("COST"))
        override = integer(card.tags.get("BACON_OVERRIDE_BG_COST"))
        if (card.tags.get("BACON_TIMEWARPED") != "1" or not card.card_id or cost is None or cost < 0
                or cost != override):
            return None
        rows.append({"entity": card.entity_id, "card_id": card.card_id, "price": cost})
    actions = {(action.source, action.choice_id) for action in observation.actions
               if action.kind == Kind.CHOOSE and action.target is None and action.sub_option_id is None}
    expected = {(row["entity"], context.request_id) for row in rows}
    if len(rows) != len(expected) or len(observation.actions) != len(expected) or actions != expected:
        return None
    return {"request": context.request_id, "visit": visit, "balance": balance, "quotes": rows,
            "exit_authorized": False}


def remaining_quotes_match(held, before, bought, balance):
    # 258741 can omit now-unaffordable candidates from the next owned request.
    # Every affordable survivor must remain, and no present tile may change.
    retained = {entity for entity, _, _ in held}
    return bool(held) and held == [row for row in before if row[0] != bought and (row[2] <= balance or row[0] in retained)]


def observed_purchase_quote(before, menu, after):
    if (before.game_id != after.game_id or before.build != after.build or before.turn != after.turn
            or before.local_player_id != after.local_player_id):
        return None
    receipts = [r for r in after.resolutions if r.origin == 'server_choices' and r.complete and r.kind == Kind.CHOOSE
                and r.block_type == f"CHOICE:{menu['request']}" and r.choice_owner == after.local_player_id
                and r.started_at_log_position is not None and r.log_position is not None
                and before.log_position < r.started_at_log_position <= r.log_position <= after.log_position]
    if len(receipts) != 1:
        return None
    bought = next((quote for quote in menu['quotes'] if quote['entity'] == receipts[0].source), None)
    return (bought, receipts[0].log_position) if bought is not None else None


def observed_timewarp_purchase(before, menu, after, current_menu):
    if menu['visit'] != current_menu['visit'] or menu['request'] == current_menu['request']:
        return None
    purchase = observed_purchase_quote(before, menu, after)
    if purchase is None:
        return None
    bought, cursor = purchase
    balance = current_menu['balance']
    if balance != menu['balance'] - bought['price']:
        return None
    prior = [(q['entity'], q['card_id'], q['price']) for q in menu['quotes']]
    held = [(q['entity'], q['card_id'], q['price']) for q in current_menu['quotes']]
    if not remaining_quotes_match(held, prior, bought['entity'], balance):
        return None
    return {**bought, 'from_request': menu['request'], 'to_request': current_menu['request'],
            'before_balance': menu['balance'], 'after_balance': balance, 'receipt_cursor': cursor}


def observed_timewarp_depletion(state, before, menu):
    """Verify the last purchase at the log line immediately before the shop closes."""
    game = state.entities.get(state.game_entity)
    player = state.entities.get(state.players.get(before.local_player_id))
    if (game is None or player is None or game.tags.get('BACON_ALT_TAVERN_IN_PROGRESS') != '1'
            or integer(game.tags.get('BACON_TIMES_VISITED_ALT_TAVERN')) != menu['visit']):
        return None
    total = integer(player.tags.get('RESOURCES'))
    used = integer(player.tags.get('RESOURCES_USED'))
    if total is None or not total > 0 or used != total:
        return None
    purchase = observed_purchase_quote(before, menu, state.observe())
    if purchase is None:
        return None
    bought, cursor = purchase
    if not bought['price'] == menu['balance'] > 0:
        return None
    return {**bought, 'from_request': menu['request'], 'before_balance': menu['balance'], 'after_balance': 0,
            'receipt_cursor': cursor, 'auto_close_cursor': state.power_lines + 1}


@dataclass(frozen=True)
class TimewarpFrame:
    frame: FrameProof
    offer: TimewarpOffer
    view: dict | None = None

    def witnessed_offer(self, current_frame, observation):
        if (self.frame is not current_frame or self.offer.game_id != observation.game_id
                or self.offer.revision != observation.revision or self.frame.match_token is None):
            raise ValueError("Timewarp evidence belongs to another client capture")
        regions = self.frame.regions
        required = ["control:chronum", *(f"entity:{quote.source}" for quote in self.offer.quotes)]
        if self.offer.leave is not None:
            required.append(f"entity:{self.offer.leave.source}")
        if any(key not in regions or not regions[key].within(*self.frame.viewport) for key in required):
            raise ValueError("Timewarp evidence lacks a visible balance, offer tile, or exit")
        return self.offer


@dataclass(frozen=True)
class TimewarpPayment:
    """A same-frame visible token balance while an owned follow-up covers the shop."""

    frame: FrameProof
    balance: int

    def matches(self, frame, observation):
        region = self.frame.regions.get("control:chronum")
        return (self.frame is frame and self.frame.game_id == observation.game_id
                and self.frame.revision == observation.revision and self.frame.log_position == observation.log_position
                and self.frame.match_token is not None and type(self.balance) is int and self.balance >= 0
                and region is not None and region.within(*self.frame.viewport))


def timewarp_inputs(view, observation, offer, vocabulary, layout):
    """An unavailable quote remains in its slot, while the mask excludes it."""
    from recruit_inputs import recruit_rules
    purchase_only = recruit_rules().get("timewarp_purchase_only", False)
    if (observation.mode != "GT_BATTLEGROUNDS" or observation.phase not in (Phase.CHOICE, Phase.RECRUIT)
            or not observation.ready or observation.options_pending or observation.local_player_id is None
            or observation.game_id != offer.game_id or observation.revision != offer.revision
            or view["global"]["turn"] != observation.turn or view["global"]["hero_select"]):
        raise ValueError("Timewarp quote does not match a complete owned live frame")
    if type(offer.balance) is not int or offer.balance < 0:
        raise ValueError("Current timewarp token balance is unknown")
    if not 0 < len(offer.quotes) <= layout["N_CHOICE"] - int(not purchase_only):
        raise ValueError("Timewarp candidate count is out of range")
    leave = offer.leave
    if (leave is None and not purchase_only) or (leave is not None and (
            leave.kind not in (Kind.CHOOSE, Kind.ACTIVATE) or leave.source is None or leave.target is not None
            or leave.sub_option_id is not None or observation.actions.count(leave) != 1)):
        raise ValueError("Timewarp exit is not independently authorized")
    if observation.phase == Phase.CHOICE:
        context = observation.interaction
        if (context is None or context.owner != observation.local_player_id or context.request_id is None
                or context.choice_type == "MULLIGAN"
                or leave is not None and (leave.kind != Kind.CHOOSE or leave.choice_id != context.request_id)):
            raise ValueError("Timewarp choices do not share an owned server request")
        cards = observation.choices
        purchase_kind = Kind.CHOOSE
        request = context.request_id
    else:
        if observation.interaction is not None or (leave is not None and leave.kind != Kind.ACTIVATE):
            raise ValueError("Timewarp shop has no independently authorized exit control")
        cards = observation.shop
        purchase_kind = Kind.BUY
        request = None
    sources = {card.entity_id: card for card in cards if leave is None or card.entity_id != leave.source}
    ids = [quote.source for quote in offer.quotes]
    if len({card.entity_id for card in cards}) != len(cards) or ids != list(sources):
        raise ValueError("Timewarp quotes do not match the complete visible offer in order")
    rows = []
    bindings = {}
    choose = layout["A_CHOOSE"]
    for slot, quote in enumerate(offer.quotes):
        card = sources.get(quote.source)
        if not card or card.card_id != quote.data.get("card_id") or quote.data.get("card_only"):
            raise ValueError("Timewarp quote is missing its exact card identity")
        if type(quote.price) is not int or quote.price < 0:
            raise ValueError("Timewarp quote lacks a current token price")
        rows.append({**quote.data, "cost": quote.price})
        action = quote.authorized
        matching = tuple(candidate for candidate in observation.actions
                         if candidate.kind == purchase_kind and candidate.source == quote.source
                         and candidate.target is None and candidate.sub_option_id is None
                         and candidate.choice_id == request)
        if matching != (() if action is None else (action,)):
            raise ValueError("Timewarp purchase lacks current matching authorization")
        if action is not None:
            if quote.price > offer.balance:
                raise ValueError("Timewarp purchase quote exceeds the witnessed token budget")
            bindings[choose + slot] = action
    if not purchase_only:
        rows.append({"card_id": None, "card_only": True})
        bindings[choose + len(offer.quotes)] = leave
    if not bindings:
        raise ValueError("Waiting for the exhausted Timewarp menu to close")
    timewarp = {**view, "global": {**view["global"], "chronum": offer.balance}, "pending": 8, "choices": rows}
    features, cards = encode(timewarp, vocabulary)
    mask = np.zeros(layout["N_ACTIONS"], dtype=bool)
    mask[list(bindings)] = True
    return features, cards, mask, bindings


def open_purchase_confirmed(action, before, after, previous_offer, current_offer, outcome):
    """Confirm one paid tile when the current Timewarp visit stays open."""
    if (current_offer is None or current_offer.game_id != after.game_id or current_offer.revision != after.revision
            or after.phase not in (Phase.CHOICE, Phase.RECRUIT) or not after.ready
            or after.options_pending or after.turn != before.turn
            or (outcome.status != Status.CONFIRMED and "matching_receipt" not in outcome.proofs)):
        return False
    spent = [quote for quote in previous_offer.quotes if quote.authorized == action]
    if len(spent) != 1 or current_offer.balance != previous_offer.balance - spent[0].price:
        return False
    held = [(quote.source, quote.data["card_id"], quote.price) for quote in current_offer.quotes]
    previous = [(quote.source, quote.data["card_id"], quote.price) for quote in previous_offer.quotes]
    observed = after.choices if after.phase == Phase.CHOICE else after.shop
    visible = [(card.entity_id, card.card_id) for card in observed
               if current_offer.leave is None or card.entity_id != current_offer.leave.source]
    return (visible == [(entity, card_id) for entity, card_id, _ in held]
            and remaining_quotes_match(held, previous, spent[0].source, current_offer.balance))


def purchase_covered_by_followup(action, before, after, offer, paid, outcome):
    context = after.interaction
    if (after.phase != Phase.CHOICE or after.turn != before.turn or not after.ready or after.options_pending
            or after.client_task_list is not None or context is None or context.choice_type != "GENERAL"
            or context.protocol != "server_single" or context.owner != after.local_player_id
            or context.request_id is None or context.request_id == action.choice_id
            or context.source_entity is None or not after.choices
            or (outcome.status != Status.CONFIRMED and "matching_receipt" not in outcome.proofs)):
        return False
    spent = [quote.price for quote in offer.quotes if quote.authorized == action]
    covered = {quote.source for quote in offer.quotes}
    if offer.leave is not None:
        covered.add(offer.leave.source)
    return len(spent) == 1 and paid == offer.balance - spent[0] and not any(
        card.entity_id in covered for card in after.choices)


def exit_confirmed(before, after, offer, outcome):
    """Confirm the exact leave input and a return to the regular tavern."""
    if (after.phase != Phase.RECRUIT or after.turn != before.turn or after.interaction is not None
            or not after.ready or after.options_pending or after.client_task_list is not None
            or "matching_receipt" not in outcome.proofs):
        return False
    if offer.leave.kind == Kind.CHOOSE:
        return "request_closed" in outcome.proofs and not after.choices
    visible = {card.entity_id for card in after.controls + after.shop}
    offered = {quote.source for quote in offer.quotes} | {offer.leave.source}
    return offer.leave.kind == Kind.ACTIVATE and bool(after.shop) and not visible.intersection(offered)
