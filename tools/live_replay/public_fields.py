"""Read established public numeric facts for the 37.2 observation producer."""

from legacy_protocol.model import Kind, Phase
from legacy_protocol.power import integer
from model_actions import power_slots
from observation import GLOBAL, GLOBAL_SEASON


PASSIVE_POWERS = {"TB_BaconShop_HP_082": "everbloom", "TB_BaconShop_HP_106": "prize_wall"}


def recruit_fields(state, observation):
    """Return witnessed raw fields, provenance and the still missing keys."""
    required = [name for name, _ in (*GLOBAL, *GLOBAL_SEASON)]
    if (observation.mode != "GT_BATTLEGROUNDS" or observation.phase not in (Phase.RECRUIT, Phase.CHOICE)
            or (observation.phase == Phase.CHOICE and (observation.hero is None or observation.turn is None))
            or not observation.ready
            or observation.options_pending or observation.revision != state.revision
            or observation.game_id != f"power-{state.generation}"):
        return {}, {}, required
    player = state.entities.get(state.players.get(observation.local_player_id))
    own = player.tags if player is not None else {}
    fields = {}
    source = {}

    def put(key, value, evidence):
        if value is not None:
            fields[key] = value
            source[key] = evidence

    put("turn", observation.turn, "current_player_turn")
    put("hero_select", 0, "recruit_phase")
    put("game_over", 0, "recruit_phase")
    put("gold", observation.gold, "current_player_resource_balance")
    put("tier", observation.tavern_tier, "current_player_tavern_level")
    put("upgrade_cost", observation.upgrade_cost, "friendly_upgrade_control")
    put("board_size", len(observation.board), "current_own_board")
    put("hand_size", len(observation.hand), "current_own_hand")
    for name, tag in (("health", "HEALTH"), ("armor", "ARMOR")):
        if observation.hero is not None and tag in observation.hero.tags:
            raw = observation.hero.health if name == "health" else integer(observation.hero.tags.get(tag))
            put(name, raw, "own_hero:" + tag)
    playing = own.get("PLAYSTATE")
    if playing in ("PLAYING", "1"):
        put("alive", 1, "own_player:PLAYSTATE")
    for name, tag in (("spell_attack", "TAVERN_SPELL_ATTACK_INCREASE"),
                      ("spell_health", "TAVERN_SPELL_HEALTH_INCREASE"),
                      ("gold_next_turn", "BACON_PLAYER_EXTRA_GOLD_NEXT_TURN")):
        put(name, integer(own.get(tag)), "own_player:" + tag)
    game = state.entities.get(state.game_entity)
    if game is not None and game.tags.get("BACON_ALT_TAVERN_IN_PROGRESS") != "1":
        saved = integer(own.get("BACON_BLACK_MARKET_EXTRA_CHRONUM"))
        if saved is not None and saved >= 0:
            put("chronum", saved, "own_player:BACON_BLACK_MARKET_EXTRA_CHRONUM")
    for name, tag in (("gem_attack", "BACON_BLOODGEMBUFFATKVALUE"), ("gem_health", "BACON_BLOODGEMBUFFHEALTHVALUE")):
        value = integer(own.get(tag))
        if value is not None and value >= 0:
            put(name, value, "own_player:" + tag)
    won = integer(own.get("BACON_WON_LAST_COMBAT"))
    damage = state.combat_hero_damage
    previous_loss = (damage is not None and player is not None and observation.turn is not None
                     and damage[:2] == (player.id, observation.turn - 1) and damage[2] is not None and damage[2] > 0)
    if observation.turn == 1 and won != 1:
        for name in ("won_last", "lost_last", "summoned_last_combat"):
            put(name, 0, "first_recruit_before_combat")
    elif previous_loss:
        if won != 1:
            put("lost_last", 1, "own_player:positive_damage_in_previous_combat")
            put("won_last", 0, "own_player:positive_damage_in_previous_combat")
    elif won in (0, 1):
        put("won_last", won, "own_player:BACON_WON_LAST_COMBAT")
        if won == 1:
            put("lost_last", 0, "own_player:confirmed_previous_win")
    deity_attack = integer(own.get("BACON_OLD_GOD_ATTACK"))
    deity_health = integer(own.get("BACON_OLD_GOD_HEALTH"))
    if deity_attack is not None and deity_attack > 0 and deity_health is not None and deity_health > 0:
        put("has_deity", 1, "own_player:positive_deity_stats")
        put("deity_attack", deity_attack, "own_player:BACON_OLD_GOD_ATTACK")
        put("deity_health", deity_health, "own_player:BACON_OLD_GOD_HEALTH")
    frozen = [integer(card.tags.get("FROZEN")) for card in observation.shop]
    if 1 in frozen:
        put("frozen", 1, "visible_shop_freeze")
    elif frozen and set(frozen) == {0}:
        put("frozen", 0, "visible_shop_unfrozen")
    controls = {card.entity_id: card for card in observation.controls}
    refresh_entities = {action.source for action in observation.actions if action.kind == Kind.REFRESH}
    refresh = [card for card in controls.values() if card.entity_id in refresh_entities
               or "reroll_button" in card.card_id.casefold()]
    refresh_tag = "BACON_FREE_REFRESH_COUNT"
    player_refreshes = integer(own.get(refresh_tag))
    button_refreshes = None
    if len(refresh) == 1:
        button = refresh[0]
        put("refresh_cost", integer(button.tags.get("INTERACTABLE_OBJECT_COST", button.cost)),
            "friendly_refresh_quote")
        if button.controller == observation.local_player_id and button.zone == "PLAY":
            button_refreshes = integer(button.tags.get(refresh_tag))
    if button_refreshes is not None:
        if button_refreshes >= 0 and player_refreshes in (None, button_refreshes):
            put("free_refreshes", button_refreshes, "friendly_refresh_control:" + refresh_tag)
    elif player_refreshes is not None and player_refreshes >= 0:
        put("free_refreshes", player_refreshes, "own_player:" + refresh_tag)
    slots = power_slots(observation)
    if len(slots) == 1 and observation.hero is not None:
        for name in ("usable", "price", "uses"):
            put(f"power1_{name}", 0, "complete_friendly_single_hero_power_row")
    for entity, slot in slots.items():
        card = controls[entity]
        authorized = any(action.kind == Kind.HERO_POWER and action.source == entity for action in observation.actions)
        passive = PASSIVE_POWERS.get(card.card_id)
        if passive and card.tags.get("HIDE_COST") == "1" and not authorized:
            for name in ("usable", "price", "uses"):
                put(f"power{slot}_{name}", 0, "verified_passive_" + passive)
            continue
        put(f"power{slot}_price", integer(card.tags.get("INTERACTABLE_OBJECT_COST", card.cost)),
            "visible_hero_power_quote")
        put(f"power{slot}_uses", integer(card.tags.get("NUM_TIMES_HERO_POWER_USED_THIS_GAME")),
            "visible_hero_power_use_counter")
        if authorized:
            put(f"power{slot}_usable", 1, "current_authorized_hero_power")
        elif observation.phase == Phase.RECRUIT:
            options = [option for option in state.options if option["entity"] == entity]
            if options and all(option["error"] in ("REQ_NOT_EXHAUSTED_HERO_POWER", "REQ_ENOUGH_MANA")
                               for option in options):
                put(f"power{slot}_usable", 0, "current_disabled_hero_power")

    return fields, source, [name for name in required if name not in fields]
