"""Project evidenced own cards and purchase quotes into the B24 recruit layout."""

from collections import defaultdict

from legacy_protocol.model import Phase
from legacy_protocol.power import integer
from model_actions import position_map
from observation import KEYWORDS, RACES


RACE_IDS = {"20": "BEAST", "15": "DEMON", "24": "DRAGON", "18": "ELEMENTAL", "17": "MECHANICAL",
            "14": "MURLOC", "23": "PIRATE", "43": "QUILBOAR", "11": "UNDEAD", "126": "ABERRATION", "92": "NAGA"}
KEYWORD_TAGS = {"IMMUNE_ATTACKING": "IMMUNE_WHILE_ATTACKING"}
BUY_CONTROLS = {"tb_baconshop_dragbuy", "tb_baconshop_dragbuy_spell"}
# These errors can block payment while still identifying the intended item.
PRICE_TARGET_ERRORS = {"NONE", "REQ_ENOUGH_MANA", "REQ_ENOUGH_HEALTH"}
MISSION_MINIONS = frozenset({
    "BG30_103", "BG35_814", "PRE15_136159", "PRE15_136262", "PRE15_135007", "PRE15_134513",
    "PRE15_135699", "PRE15_134527", "PRE15_135872", "PRE15_134585", "PRE15_135989", "PRE15_134595",
    "PRE15_135473", "BG36_763", "PRE15_136112",
})
MINION_FIELDS = ("attack", "health", "max_health", "tier", "golden", "attached", "shield_hits", "keywords", "races",
                 "mission_progress", "granted_summons")
ITEM_FIELDS = ("cost", "locked", "temporary", "combined", "frozen", "kept", "marked", "held_gold", "spell_bonus")


def purchase_offer_rows(state, observation):
    shop = {card.entity_id: card for card in observation.shop}
    for option in state.options:
        entity = state.entities.get(option["entity"])
        if entity is None or entity.card_id.casefold() not in BUY_CONTROLS:
            continue
        control = entity.card()
        if control.controller != observation.local_player_id or control.zone != "PLAY":
            continue
        is_minion = entity.card_id.casefold() == "tb_baconshop_dragbuy"
        def matches(eid):
            return eid in shop and (shop[eid].card_type == "MINION") == is_minion
        targets = {eid for eid, error in option.get("target_rows", ())
                   if error in PRICE_TARGET_ERRORS and matches(eid)}
        # The 258741 buy control points to its shop entity with tag 2442.
        # When the client also supplies a target list both sources must agree.
        linked = integer(control.tags.get("2442"))
        if linked is not None:
            if not matches(linked) or (targets and targets != {linked}):
                continue
            targets = {linked}
        yield option, control, targets, shop


def purchase_quotes(state, observation):
    prices = defaultdict(set)
    for option, control, targets, _ in purchase_offer_rows(state, observation):
        price = integer(control.tags.get("INTERACTABLE_OBJECT_COST", control.tags.get("COST")))
        if price is not None and price >= 0 and option.get("error", "NONE") in PRICE_TARGET_ERRORS:
            for eid in targets:
                prices[eid].add(price)
    return {eid: next(iter(quoted)) for eid, quoted in prices.items() if len(quoted) == 1}


def denied_purchase_resources(state, observation, associations):
    """Use an explicit denial only for the shop entity bound to that buy control."""
    result = defaultdict(set)
    for option, control, targets, shop in purchase_offer_rows(state, observation):
        for eid, error in option.get("target_rows", ()):
            if eid in targets and error in ("REQ_ENOUGH_MANA", "REQ_ENOUGH_HEALTH"):
                result[eid].add("gold" if error == "REQ_ENOUGH_MANA" else "health")
        if len(targets) == 1:
            associations[control.entity_id] = next(iter(targets))
        elif targets:
            associations.pop(control.entity_id, None)
        eid = associations.get(control.entity_id)
        error = option.get("error")
        if eid in shop and error in ("REQ_ENOUGH_MANA", "REQ_ENOUGH_HEALTH"):
            result[eid].add("gold" if error == "REQ_ENOUGH_MANA" else "health")
    return {eid: next(iter(values)) for eid, values in result.items() if len(values) == 1}


def flags(tags, field, key):
    value = integer(tags.get(key))
    return {field: bool(value)} if value in (0, 1) else {}


def public_mission_progress(normal, tags):
    """Only convert a remaining counter when its meaning and native goal are known."""
    if normal not in ("PRE15_134513", "BG37_001") or tags.get("BACON_MISSION") != "1":
        return None
    remaining = integer(tags.get("TAG_SCRIPT_DATA_NUM_1"))
    goal = integer(tags.get("TAG_SCRIPT_DATA_NUM_2"))
    if goal == 5 and remaining is not None and 0 <= remaining <= goal:
        return (goal - remaining) / goal
    return None


def minion_facts(card, definition):
    tags = card.tags
    result = {"card_id": card.card_id}
    max_health = integer(tags.get("HEALTH"))
    for field, value in (("attack", card.attack), ("health", card.health), ("max_health", max_health),
                         ("tier", card.tier if card.tier is not None else definition["tier"])):
        if value is not None:
            result[field] = value
    golden = bool(definition.get("normal"))
    premium = tags.get("PREMIUM")
    if premium is None or premium in (("1", "GOLDEN") if golden else ("0", "NORMAL")):
        result["golden"] = golden
    race = tags.get("CARDRACE")
    declared = tuple(definition.get("races", ()))
    if race in ("26", "ALL") or (race is None and declared == ("ALL",)):
        result["races"] = RACES
    elif not set(declared).difference(RACES) and (
            race is None or RACE_IDS.get(race, race) in declared or (not declared and race in ("0", "NONE", "INVALID"))):
        result["races"] = declared
    bits = {name: integer(tags.get(KEYWORD_TAGS.get(name, name), tags.get(name))) for name in KEYWORDS}
    if all(bit in (0, 1) for bit in bits.values()):
        result["keywords"] = tuple(name for name in KEYWORDS if bits[name])
    if bits["DIVINE_SHIELD"] == 0:
        result["shield_hits"] = 0
    base = definition.get("normal") or definition.get("id")
    if base and base not in MISSION_MINIONS and tags.get("BACON_MISSION") != "1":
        result["mission_progress"] = 0.0
    elif (progress := public_mission_progress(base, tags)) is not None:
        result["mission_progress"] = progress
    return result


def purchase_resource(quote, tags):
    if quote is None:
        return None
    if quote == 0:
        return "free"
    pays_health = integer(tags.get("BACON_COSTS_HEALTH_TO_BUY"))
    if pays_health in (0, 1):
        return "health" if pays_health else "gold"
    return None


def card_facts(card, definition, zone, quote):
    is_minion = card.card_type == "MINION"
    if is_minion != (definition["kind"] == "minion"):
        raise ValueError(f"Model and visible card types disagree for entity {card.entity_id}")
    if zone == "board":
        if not is_minion:
            raise ValueError(f"The board contains non-minion entity {card.entity_id}")
        return minion_facts(card, definition)
    item = {"card_id": card.card_id, "is_minion": is_minion}
    if is_minion:
        item["minion"] = minion_facts(card, definition)
    else:
        item["tier"] = definition["tier"]
    if zone == "shop":
        item.update(locked=0, temporary=False, combined=False, held_gold=0, spell_bonus=0)
        item.update(flags(card.tags, "frozen", "FROZEN"))
        if quote is not None:
            item["cost"] = quote
            resource = purchase_resource(quote, card.tags)
            if resource is not None:
                item["purchase_resource"] = resource
    else:
        item.update(cost=0, kept=False)
    return item


def missing_fields(zones):
    unknown = []
    for zone, cards in zones.items():
        for eid, card in cards.items():
            path = f"{zone}.entity:{eid}"
            if zone == "board":
                unknown.extend(f"{path}.{key}" for key in MINION_FIELDS if key not in card)
                continue
            unknown.extend(f"{path}.{key}" for key in ITEM_FIELDS if key not in card)
            if card["is_minion"]:
                unknown.extend(f"{path}.minion.{key}" for key in MINION_FIELDS if key not in card["minion"])
            elif "spell_data" not in card:
                unknown.append(f"{path}.spell_data")
    return tuple(unknown)


def recruit_cards(state, observation, layout, vocabulary, definitions):
    if (observation.mode != "GT_BATTLEGROUNDS" or observation.phase not in (Phase.RECRUIT, Phase.CHOICE)
            or not observation.ready or observation.options_pending
            or state.local_player_id != observation.local_player_id or state.revision != observation.revision
            or state.build != observation.build or state.mode != observation.mode
            or observation.game_id != f"power-{state.generation}" or observation.log_position != state.power_lines):
        raise ValueError("Own cards require a matching solo recruit snapshot")
    # Recruit Options may have been invalidated or suspended by the menu.
    quotes = purchase_quotes(state, observation) if observation.phase == Phase.RECRUIT else {}
    own = observation.local_player_id
    zones = {}
    seen = set()
    for zone in ("board", "hand", "shop"):
        cards = getattr(observation, zone)
        indexed = position_map(cards, layout["N_" + zone.upper()])
        if seen.intersection(indexed):
            raise ValueError("One visible entity is repeated across recruit zones")
        seen.update(indexed)
        result = {}
        for card in cards:
            if ((zone != "shop" and card.controller != own) or (zone == "shop" and card.controller in (None, own))
                    or card.zone != ("HAND" if zone == "hand" else "PLAY")):
                raise ValueError(f"Entity {card.entity_id} does not belong to {zone}")
            if card.card_id not in vocabulary:
                raise ValueError(f"Entity {card.entity_id} is absent from the B24 vocabulary")
            definition = definitions[vocabulary[card.card_id] - 1]
            result[card.entity_id] = card_facts(card, definition, zone, quotes.get(card.entity_id))
        zones[zone] = result
    return zones
