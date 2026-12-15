from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def desktop_path(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    for path in ("desktop", "tools/live_replay"):
        monkeypatch.syspath_prepend(str(root / path))


def test_public_context_ignores_historical_cards_and_updates_hero(desktop_path):
    from legacy_client.live.facts import context_facts
    from legacy_client.live.legacy_protocol.power import Entity

    entities = {1: Entity(1), 2: Entity(2, "questless", tags={"ZONE": "SECRET", "CONTROLLER": "1"}),
                3: Entity(3, "other", tags={"ZONE": "SECRET", "CONTROLLER": "4"}),
                4: Entity(4, "hidden", tags={"ZONE": "7", "CONTROLLER": "1"}),
                5: Entity(5, "BG_OldGod", tags={"ZONE": "SECRET", "CONTROLLER": "1", "BACON_DEITY_SIGIL": "1"}),
                6: SimpleNamespace(card_id="history", tags={"ZONE": "GRAVEYARD"})}
    for seat in range(2, 9):
        entities[seat + 10] = Entity(seat + 10, f"hero{seat}", tags={
            "PLAYER_ID": str(seat), "PLAYER_LEADERBOARD_PLACE": str(seat),
            "CARDTYPE": "3", "ZONE": "6", "HEALTH": "20", "TECH_LEVEL": "3"})
    entities[20] = Entity(20, "clone", tags={**entities[12].tags, "BACON_COMBAT_PHASE_HERO": "1"})
    state = SimpleNamespace(players={1: 1}, entities=entities, game_entity=None, build="260263")
    reader = SimpleNamespace(state=state, combat_seen=False, last_opponent=None, seen_boards={}, encounter_turns={})
    data = dict(local_player_id=1, game_id="g", revision=1, turn=4, controls=[], shop=[])
    view = context_facts(reader, data, {})["view"]
    assert view["secrets"] == ["questless"]
    assert "secrets.numeric_zone_mapping" in view["unknown"]
    assert [o["hero"] for o in view["opponents"]] == [f"hero{s}" for s in range(2, 9)]
    entities[12].card_id = "replacement"
    entities[2].tags["ZONE"] = "GRAVEYARD"
    after = context_facts(reader, dict(data, revision=2), {})["view"]
    assert after["opponents"][0]["hero"] == "replacement"
    assert not after["secrets"]


def test_only_sustained_waits_display_elapsed_time(desktop_path):
    from client_match import status_text

    status = dict(state="waiting", detail="receipt_overdue")
    assert status_text(status, elapsed=4.99) == status_text(status)
    assert status_text(status, elapsed=6.3).endswith("6 秒")
    assert status_text(dict(state="running", detail="play"), elapsed=8) == "出牌"
