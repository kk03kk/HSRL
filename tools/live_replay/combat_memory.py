"""Visible combat encounters and the separately verified B24 opening-board memory."""

from dataclasses import dataclass

from geometry import current_frame
from legacy_protocol.model import Card, Phase
from legacy_protocol.power import integer
from public_opponents import visible_opponents
from recruit_cards import MINION_FIELDS, minion_facts


@dataclass(frozen=True)
class Encounter:
    turn: int
    player_id: int
    hero_entity: int
    combat_controller: int
    ghost: bool | None
    cards: tuple[Card, ...]
    log_position: int


def encounter_from_state(state, observation):
    local = observation.local_player_id
    owner = state.entities.get(state.players.get(local))
    if (observation.phase != Phase.COMBAT or observation.mode != "GT_BATTLEGROUNDS"
            or observation.turn is None or observation.log_position != state.power_lines
            or observation.revision != state.revision or observation.game_id != f"power-{state.generation}"
            or observation.build != state.build or observation.local_player_id != state.local_player_id
            or owner is None or owner.tags.get("PLAYSTATE") not in ("PLAYING", "1")
            or integer(owner.tags.get("BACON_CURRENT_COMBAT_PLAYER_ID")) != local):
        return None
    cards = tuple(entity.card() for entity in state.entities.values())
    clones = [card for card in cards if card.card_type == "HERO" and card.zone == "PLAY"
              and card.controller not in (None, local) and card.tags.get("BACON_COMBAT_PHASE_HERO") == "1"]
    if len(clones) != 1:
        return None
    clone = clones[0]
    seat = integer(clone.tags.get("PLAYER_ID"))
    if seat not in {row.player_id for row in visible_opponents(state, observation)}:
        return None
    expected = integer(owner.tags.get("NEXT_OPPONENT_PLAYER_ID"))
    if expected not in (None, 0, seat):
        return None
    board = tuple(sorted((card for card in cards if card.controller == clone.controller and card.zone == "PLAY"
                          and card.card_type == "MINION"), key=lambda card: card.position))
    if (len(board) > 7 or [card.position for card in board] != list(range(1, len(board) + 1))
            or any(not card.card_id for card in board)):
        return None
    ghost = integer(clone.tags.get("OPPONENT_SIDE_GHOSTLY"))
    return Encounter(observation.turn, seat, clone.entity_id, clone.controller,
                     bool(ghost) if ghost in (0, 1) else None, board, observation.log_position)


class CombatMemory:
    def __init__(self):
        self.scope = None
        self.first_attack = {}
        self.openings = {}

    def align(self, session, match, game, player):
        scope = (session, match, game, player)
        if self.scope != scope:
            self.scope = scope
            self.first_attack.clear()
            self.openings.clear()

    def before_attack(self, state, *, session, match):
        """Record a diagnostic sample once. Opening effects can already have resolved."""
        own = state.entities.get(state.players.get(state.local_player_id))
        game = state.entities.get(state.game_entity)
        if own is None or game is None or game.tags.get("BACON_IN_COMBAT_PHASE") != "1":
            return
        turn = integer(own.tags.get("TURN"))
        if turn is None:
            return
        self.align(session, match, f"power-{state.generation}", state.local_player_id)
        if turn not in self.first_attack:
            self.first_attack[turn] = encounter_from_state(state, state.observe())

    def verify_opening(self, state, observation, frame, entity_fields, definitions, vocabulary, *, foreground, now):
        """Accept a pre-effect scene supplied by the verified capture path, never an attack sample."""
        scene = frame.regions.get("scene:combat_before_opening_effects")
        if (scene is None or not scene.within(*frame.viewport) or frame.origin is None
                or not frame.match_token or frame.log_position is None or frame.log_position != state.power_lines
                or not current_frame(frame, observation, foreground=foreground, now=now)):
            raise ValueError("The current capture does not establish a combat opening before effects")
        self.align(frame.session, frame.match_token, observation.game_id, observation.local_player_id)
        if observation.turn in self.first_attack or observation.turn in self.openings:
            raise ValueError("This combat is already underway or has a verified opening")
        encounter = encounter_from_state(state, observation)
        if encounter is None:
            raise ValueError("The visible opponent combat hero or minion order is ambiguous")
        required = {f"portrait:{encounter.hero_entity}", *(f"entity:{card.entity_id}" for card in encounter.cards)}
        if not encounter.cards:
            required.add("empty:opponent_board")
        if any(key not in frame.regions or not frame.regions[key].within(*frame.viewport) for key in required):
            raise ValueError("The combat opponent or one of its minions lacks visual evidence")
        centers = {key: frame.regions[key].center for key in required}
        if any(other != key and frame.regions[other].contains(point)
               for key, point in centers.items() for other in required):
            raise ValueError("Combat portrait or minion regions overlap")
        if entity_fields.keys() - {card.entity_id for card in encounter.cards}:
            raise ValueError("Supplemental combat facts include an entity outside the witnessed warband")
        board = []
        for card in encounter.cards:
            slot = vocabulary.get(card.card_id)
            if slot is None or definitions[slot - 1]["kind"] != "minion":
                raise ValueError("A combat minion has no stable B24 identity")
            row = minion_facts(card, definitions[slot - 1])
            extra = entity_fields.get(card.entity_id, {})
            if extra.keys() - set(MINION_FIELDS) or any(value is None for value in extra.values()):
                raise ValueError("Invalid supplemental combat fields")
            for field, value in extra.items():
                known = row.get(field)
                if known is not None and (tuple(known) != tuple(value) if field in ("keywords", "races") else known != value):
                    raise ValueError(f"Combat evidence conflicts at entity {card.entity_id}.{field}")
                row[field] = value
            if set(MINION_FIELDS) - row.keys():
                raise ValueError(f"Combat entity {card.entity_id} lacks complete B24 fields")
            board.append(row)
        self.openings[encounter.turn] = encounter, tuple(board)
        return encounter

    def model_facts(self, observation):
        if observation.phase != Phase.RECRUIT or observation.turn is None:
            return {}
        if self.scope is None or self.scope[2:] != (observation.game_id, observation.local_player_id):
            return {}
        rows = {}
        continuous = True
        for turn in range(observation.turn - 1, 0, -1):
            if turn not in self.openings:
                continuous = False
                break
            encounter, board = self.openings[turn]
            rows.setdefault(encounter.player_id, {}).setdefault("seen_board", board)
        if continuous:
            for seat in set(range(1, 9)) - {observation.local_player_id}:
                rows.setdefault(seat, {}).setdefault("seen_board", ())
        previous = self.openings.get(observation.turn - 1)
        if previous is not None and previous[0].ghost is not None:
            encounter = previous[0]
            for seat in set(range(1, 9)) - {observation.local_player_id}:
                rows.setdefault(seat, {})["last"] = bool(not encounter.ghost and seat == encounter.player_id)
        return rows
