"""Extract public leaderboard seats without confusing combat clones with players."""

from dataclasses import dataclass

from legacy_protocol.model import Phase
from legacy_protocol.power import integer as number


@dataclass(frozen=True)
class Opponent:
    player_id: int
    hero_entity: int
    tavern_tier: int | None
    position: int | None


def integer(tags, key, low, high):
    value = tags.get(key)
    if value is None or not str(value).isdigit():
        return None
    integer_value = int(value)
    return integer_value if low <= integer_value <= high else None


def visible_opponents(state, observation):
    if (observation.mode != "GT_BATTLEGROUNDS" or observation.local_player_id is None
            or observation.phase not in (Phase.RECRUIT, Phase.CHOICE, Phase.COMBAT)):
        return ()
    local = observation.local_player_id
    heroes = {}
    ambiguous = set()
    for entity in state.entities.values():
        tags = entity.tags
        if str(tags.get("BACON_COMBAT_PHASE_HERO", "0")) == "1" or "PLAYER_LEADERBOARD_PLACE" not in tags:
            continue
        player_id = integer(tags, "PLAYER_ID", 1, 8)
        if player_id is None or player_id == local:
            continue
        card = entity.card()
        if card.card_type != "HERO" or card.zone not in ("SETASIDE", "PLAY"):
            continue
        position = integer(tags, "PLAYER_LEADERBOARD_PLACE", 1, 8)
        tier = integer(tags, "PLAYER_TECH_LEVEL", 1, 6)
        if player_id in heroes:
            ambiguous.add(player_id)
        heroes[player_id] = Opponent(player_id, card.entity_id, tier, position)
    return tuple(row for player_id, row in sorted(heroes.items()) if player_id not in ambiguous)


def public_opponent_facts(state, observation):
    """Roster in B24 seat order, with rank and elimination kept distinct."""
    local_id = observation.local_player_id
    if local_id not in range(1, 9):
        raise ValueError("B24 opponent order requires a known eight-seat identity")
    own = state.entities.get(state.players.get(local_id))
    next_id = integer(own.tags, "NEXT_OPPONENT_PLAYER_ID", 1, 8) if own is not None else None
    order = tuple((local_id - 1 + offset) % 8 + 1 for offset in range(1, 8))
    rows = {seat: {} for seat in order}
    for witness in visible_opponents(state, observation):
        hero = state.entities[witness.hero_entity].card()
        card_values = rows[witness.player_id]
        if hero.card_id:
            card_values["hero"] = hero.card_id
        if hero.health is not None:
            card_values["health"] = hero.health
        armor = number(hero.tags.get("ARMOR"))
        if armor is not None:
            card_values["armor"] = armor
        if witness.tavern_tier is not None:
            card_values["tier"] = witness.tavern_tier
        other = state.entities.get(state.players.get(witness.player_id))
        outcome = other.tags.get("PLAYSTATE") if other is not None else None
        if outcome in ("PLAYING", "1"):
            card_values.update(alive=True, placement=0)
        elif (outcome in ("LOSING", "LOST", "CONCEDED", "5", "8")
                or (hero.health is not None and hero.health <= 0)):
            card_values["alive"] = False
            if witness.position is not None:
                card_values["placement"] = witness.position
        elif (outcome is None and observation.ready and observation.turn is not None
              and observation.phase in (Phase.RECRUIT, Phase.CHOICE) and witness.position is not None
              and hero.health is not None and hero.health > 0):
            card_values.update(alive=True, placement=0)
    global_values = {}
    if next_id in rows:
        for seat, row in rows.items():
            if seat != next_id:
                row["next"] = False
        next_alive = rows[next_id].get("alive")
        if next_alive is not None:
            rows[next_id]["next"] = next_alive
            global_values["next_ghost"] = int(not next_alive)
    if own is not None and own.tags.get("PLAYSTATE") in ("PLAYING", "1") and all("alive" in row for row in rows.values()):
        global_values["alive_count"] = 1 + sum(row["alive"] for row in rows.values())
    if observation.phase == Phase.RECRUIT and observation.turn == 1:
        for row in rows.values():
            row.update(last=False, seen_board=())
    return rows, global_values
