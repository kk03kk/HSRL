"""Translate the legacy public view into the verified release tensor layout."""
from .action_profiles import PROFILES
from .contracts import Blocked
from observation import GLOBAL, GLOBAL_SEASON, KEYWORDS, RACES, encode as release_encode, native_width

RACE_NAMES = RACES
KEYWORD_NAMES = KEYWORDS
# The bridge uses these raw field names in the same order as native 37.2 globals.
GLOBAL_FIELD_NAMES = (
    "turn hero_select game_over alive me_alive health armor gold max_gold_bonus gold_next_turn tier "
    "upgrade_price refresh_price free_refreshes frozen power0_usable power0_price "
    "power0_uses_game power1_usable power1_price power1_uses_game can_dark_gift dark_gift_uses "
    "trinket_count deity_atk deity_hp won_last lost_last spell_atk spell_hp gem_atk gem_hp board_len "
    "hand_len deity_present next_is_ghost tavern_atk tavern_hp chronum"
).split()


def minion(row):
    return dict(row, card_id=row.get("model_card_id", row["card_id"]),
                mission_progress=row.get("mission_progress", 0), granted_summons=row.get("granted_summons", 0))


def item(row):
    if row.get("card_only"):
        return row
    result = dict(row, held_gold=row.get("held_gold", 0), spell_bonus=row.get("spell_bonus", 0))
    if row["is_minion"]:
        result["minion"] = minion(row["minion"])
        result["card_id"] = result["minion"]["card_id"]
    return result


def encode(view, vocabulary, remaining=None, *, action_cap=PROFILES['37.2-hsrl'].actions, used=None,
           freeze_presses=0, freeze_cap=PROFILES['37.2-hsrl'].freezes):
    if remaining is None:
        remaining = action_cap
    if used is None:
        used = action_cap - remaining
    try:
        state = {key: view["global"][old] for (key, _), old in zip(GLOBAL, GLOBAL_FIELD_NAMES, strict=True)}
        state.update({key: view["global"].get(key, 0) for key, _ in GLOBAL_SEASON})
        for key in ("undead_atk", "gold_spent_turn", "beast_bonus", "hand_queue", "active_effects"):
            if key in view["global"]:
                state[key] = view["global"][key]
        if "minion_price" in view["global"]:
            state["minion_cost"] = view["global"]["minion_price"]
        races = tuple(r for r, present in zip(RACES, view["lobby_races"], strict=True) if present)
        if view["pending"] == 1:
            from hero_selection import HeroLobby, make_view
            # The client sets BACON_GLOBAL_OLD_GOD_DBID even in lobbies
            # without Aberrations. Only the witnessed tribe list enables it.
            deity = view.get("opening_deity") if "ABERRATION" in races else None
            return release_encode(make_view([row["card_id"] for row in view["choices"]], HeroLobby(races, deity, 0, "")), vocabulary)
        others = []
        for opponent in view["opponents"]:
            if opponent is None:
                opponent = dict(hero=None, alive=1, health=30, armor=0, tier=1, placement=0,
                                last=False, next=False, seen_board=())
            others.append(dict(opponent, seen_board=[minion(row) for row in opponent["seen_board"]]))
        budget = (
            {"used_fraction": used / action_cap, "remaining_fraction": remaining / action_cap}
            if native_width() not in (4127, 4707) else
            {"remaining_actions": remaining / action_cap,
             "remaining_freezes": max(0, freeze_cap - freeze_presses),
             "remaining_moves": 0.0}
        )
        adapted = dict(view, format="hsrl.live-public-view.37.2", lobby_races=races,
                       opponents=others, board=[minion(row) for row in view["board"]],
                       action_budget=budget)
        adapted["global"] = state
        for zone in ("hand", "shop", "choices"):
            adapted[zone] = [item(row) for row in view[zone]]
        return release_encode(adapted, vocabulary)
    except (KeyError, ValueError, TypeError) as exc:
        raise Blocked("37.2 public view: " + str(exc)) from exc
