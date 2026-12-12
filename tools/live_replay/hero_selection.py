"""B24 hero selection from an owned offer and separately confirmed lobby facts."""

from dataclasses import dataclass
import re
import unicodedata

import numpy as np

from geometry import current_frame
from legacy_protocol.model import Kind, Phase
from legacy_protocol.power import integer
from observation import GLOBAL, GLOBAL_SEASON, encode, RACES


RACE_HEADER = "本局对战中的随从类型"
HERO_OFFER_HEADER = "选择一个英雄"
RACE_HEADERS = (RACE_HEADER, HERO_OFFER_HEADER)
RACE_NAMES = {
    "野兽": "BEAST", "恶魔": "DEMON", "龙": "DRAGON", "元素": "ELEMENTAL", "机械": "MECHANICAL",
    "鱼人": "MURLOC", "海盗": "PIRATE", "野猪人": "QUILBOAR", "亡灵": "UNDEAD",
    "畸变怪": "ABERRATION", "纳迦": "NAGA",
}
DEITIES = {"BGFYM_000", "BGFYM_011", "PRE15_132510"}


@dataclass(frozen=True)
class HeroLobby:
    races: tuple[str, ...]
    deity: tuple[str, int, int] | None
    revision: int
    game_id: str


def owned_hero_offer(observation):
    context = observation.interaction
    return (observation.phase == Phase.CHOICE and observation.mode == "GT_BATTLEGROUNDS"
            and observation.ready and not observation.options_pending and context is not None
            and context.choice_type == "MULLIGAN" and observation.local_player_id is not None
            and context.owner == observation.local_player_id and context.request_id is not None
            and context.min_select == context.max_select == 1
            and context.display_state not in ("waiting", "hidden"))


def races_from_panel(rows):
    """Read a labeled Chinese list from the confirmed available-races panel."""
    text_rows = []
    for text, score, (x, y) in rows:
        text = unicodedata.normalize("NFKC", text).strip()
        if text:
            if not (.90 <= score <= 1 and 0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError("The available-races panel contains unverified text")
            text_rows.append((y, x, text))
    lines = []
    pending = []
    for y, x, text in sorted(text_rows):
        if pending and y - pending[0][0] > .03:
            lines.append(" ".join(row[2] for row in sorted(pending, key=lambda row: row[1])))
            pending.clear()
        pending.append((y, x, text))
    if pending:
        lines.append(" ".join(row[2] for row in sorted(pending, key=lambda row: row[1])))
    text = " ".join(lines)
    head, separator, roster = text.partition(":")
    if not separator:
        for header in RACE_HEADERS:
            if text.startswith(header + " "):
                head, roster = header, text[len(header) + 1:]
                break
    if head.strip() not in RACE_HEADERS:
        raise ValueError("The available-races header was not observed")
    compact = re.sub(r"[、,\s]|以及|和", "", roster)
    names = re.findall("|".join(RACE_NAMES), compact)
    if len(names) != 5 or len(set(names)) != 5 or "".join(names) != compact:
        raise ValueError("Five distinct names must be read from the available-races list")
    return tuple(RACE_NAMES[name] for name in names)


def hero_lobby_from_panel(state, observation, frame, rows, *, foreground, now, deities):
    area = frame.regions.get("panel:available_races")
    if (not owned_hero_offer(observation) or frame.origin is None or frame.match_token is None
            or frame.log_position is None or area is None or not area.within(*frame.viewport)
            or state.revision != observation.revision or observation.game_id != f"power-{state.generation}"
            or state.build != observation.build or state.mode != observation.mode
            or state.local_player_id != observation.local_player_id or state.power_lines != frame.log_position
            or not current_frame(frame, observation, foreground=foreground, now=now)):
        raise ValueError("No current owned hero offer and verified available-races panel")
    races = races_from_panel(rows)
    deity_facts = None
    if "ABERRATION" in races:
        game = state.entities.get(state.game_entity)
        dbf = integer(game.tags.get("BACON_GLOBAL_OLD_GOD_DBID")) if game is not None else None
        deity_facts = deities.get(dbf)
        if deity_facts is None or deity_facts[0] not in DEITIES:
            raise ValueError("The current lobby deity DBF is unknown")
    return HeroLobby(races, deity_facts, observation.revision, observation.game_id)


def make_view(choices, lobby):
    races = set(lobby.races)
    if len(lobby.races) != 5 or len(races) != 5 or races.difference(RACES):
        raise ValueError("Five distinct lobby tribes must be confirmed")
    if not 2 <= len(choices) <= 4 or any(not card_id for card_id in choices):
        raise ValueError("Hero options must contain two to four known cards")
    if (lobby.deity is None) != ("ABERRATION" not in races):
        raise ValueError("The offered lobby and the confirmed deity disagree")
    deity_card, deity_attack, deity_health = lobby.deity or (None, 0, 0)
    state = dict.fromkeys([name for name, _ in (*GLOBAL, *GLOBAL_SEASON)], 0)
    state.update(hero_select=1, alive_count=8, alive=1, health=30, tier=1, upgrade_cost=6,
                 refresh_cost=1, has_deity=int(deity_card is not None),
                 deity_attack=deity_attack, deity_health=deity_health)
    return {
        "format": "hsrl.live-public-view.37.2", "unknown": (), "global": state, "lobby_races": lobby.races,
        "hero": None, "power0": None, "power1": None, "deity": deity_card, "pending_source": None,
        "quests": (), "owned_rewards": (), "pending": 1, "secrets": (), "board": (), "hand": (), "shop": (),
        "choices": [{"card_id": card_id, "card_only": True} for card_id in choices], "trinkets": (),
        "opponents": [{"alive": True} for _ in range(7)],
        "action_budget": {"remaining_actions": 1, "remaining_freezes": 1, "remaining_moves": 0,
                          "used_fraction": 0, "remaining_fraction": 1},
    }


def hero_inputs(observation, lobby, vocabulary, layout):
    """Return B24 inputs and unique server authorizations for this hero offer."""
    if not owned_hero_offer(observation):
        raise ValueError("No complete owned solo Battlegrounds hero offer")
    context = observation.interaction
    if observation.game_id != lobby.game_id or observation.revision < lobby.revision:
        raise ValueError("Lobby facts belong to a different snapshot")
    choices = tuple(card for card in observation.choices
                    if str(card.tags.get("BACON_LOCKED_MULLIGAN_HERO", "0")) != "1")
    if any(card.card_type != "HERO" for card in choices) or len({card.entity_id for card in choices}) != len(choices):
        raise ValueError("Hero offer lacks unique hero entities")
    offered = {card.entity_id for card in choices}
    available = [action for action in observation.actions if action.kind == Kind.CHOOSE and action.source in offered
                 and action.choice_id == context.request_id and action.target is None]
    by_entity = {action.source: action for action in available}
    if len(available) != len(choices) or by_entity.keys() != offered:
        raise ValueError("Each hero requires an explicit unique server choice")
    view = make_view([card.card_id for card in choices], lobby)
    floats, cards = encode(view, vocabulary)
    mask = np.zeros(layout["N_ACTIONS"], dtype=bool)
    bindings = {layout["A_CHOOSE"] + slot: by_entity[card.entity_id] for slot, card in enumerate(choices)}
    mask[list(bindings)] = True
    return floats, cards, mask, bindings
