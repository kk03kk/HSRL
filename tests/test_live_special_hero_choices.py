"""Native-backed checks for special choices. No client or desktop input required."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_faelin_opening_discoveries_precede_resources(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))
    from legacy_client.live.legacy_protocol.power import Entity, PowerState
    from legacy_client.live.lifecycle import server_single_request

    state = PowerState(1)
    state.mode = "GT_BATTLEGROUNDS"
    state.players[1] = 2
    player = state.entities[2] = Entity(2, tags=dict(TURN="1", PLAYER_TECH_LEVEL="1"))
    power = state.entities[12] = Entity(12, "BG22_HERO_201p", tags=dict(
        CONTROLLER="1", ZONE="PLAY", CARDTYPE="HERO_POWER"))
    for request, tier in enumerate((6, 4, 2), 2):
        state.choice = dict(id=request, owner=1, type="GENERAL", min=1, max=1, source_entity=12)
        for slot in range(3):
            eid = 100 * request + slot
            state.entities[eid] = Entity(eid, f"card_{eid}", tags=dict(
                CONTROLLER="1", ZONE="SETASIDE", CARDTYPE="MINION", TECH_LEVEL=str(tier)))
            state.choice_rows[slot] = eid
        data = state.observe().to_dict()
        assert data["gold"] == 0 and server_single_request(data)[1] == request
        assert "RESOURCES" not in player.tags
    state.choice_display[4] = "hidden"
    assert not server_single_request(state.observe().to_dict())
    state.choice_display.clear()
    power.tags["CONTROLLER"] = "3"
    assert "gold_unknown" in state.observe().warnings
    power.tags["CONTROLLER"] = "1"
    state.choice["source_entity"] = 20
    assert state.observe().gold is None
    state.choice["source_entity"] = 12
    player.tags["TURN"] = "2"
    assert state.observe().gold is None
    player.tags["RESOURCES"] = "4"
    assert state.observe().gold == 4


@pytest.mark.parametrize("hero,seed,slot,kind", [
    ("TB_BaconShop_HERO_72", 3721223, 0, 2),
    ("BG24_HERO_100", 3721212, 1, 7),
])
def test_ingame_hero_wager_and_quest_rewards(monkeypatch, hero, seed, slot, kind):
    root = Path(__file__).resolve().parents[1]
    for path in (root / "desktop", root / "tools/live_replay"):
        monkeypatch.syspath_prepend(str(path))
    tg = pytest.importorskip("taverngym")
    from legacy_client.live.actions import bind_actions
    from legacy_client.live.adaptive import AdaptiveProjector
    from legacy_client.live.encoding import encode
    from legacy_client.live.legacy_protocol.power import Entity, PowerState
    from legacy_client.live.vision import Geometry

    game = tg.Game(seed, tg.hsrl_config_json())
    assert json.loads(game.view(0))["me"]["pending"]["options"][slot]["id"] == hero
    game.step(0, 30 + slot)
    for i in range(1, 8):
        if game.needs_action(i):
            game.bot_play(i)
    if kind == 2:
        game.step(0, 4)
    offer = json.loads(game.view(0))["me"]["pending"]
    definitions = json.loads((root / "crates/taverngym/data/cards-37.2.json").read_bytes())["cards"]
    projector = AdaptiveProjector({"allowed_builds": ["258741"]}, {c["id"]: c for c in definitions})
    state = PowerState(1)
    state.players[1] = 2
    state.entities[2] = Entity(2)
    state.entities[12] = Entity(12, "TB_BaconShop_HP_081" if kind == 2 else "BG24_HERO_100p")
    reader = SimpleNamespace(state=state, caught_up=True, history_complete=True, latest_time=1,
                             combat_seen=False, spectating=False, live_tail_current=lambda: True)
    data = dict(local_player_id=1, hero=dict(card_id=hero, entity_id=10, health=30, tags={}),
                phase="choice", turn=1, gold=3, tavern_tier=1, upgrade_cost=5, game_id="test",
                build="258741", mode="GT_BATTLEGROUNDS", revision=1, captured_at=1, ready=True,
                options_pending=False, warnings=[], hand=[], shop=[], board=[], controls=[],
                choices=[], choice_rewards=[], interaction=dict(mode="choice", owner=1, request_id=123,
                                                                source_entity=12, choice_type="GENERAL"))
    for i, option in enumerate(offer["options"]):
        tags = {"BACON_HERO_CAN_BE_DRAFTED": "0"}
        if kind == 7:
            tags = dict(QUEST="1", TAG_SCRIPT_DATA_ENT_1=str(200+i), QUEST_PROGRESS_TOTAL=str(option["goal"]))
            data["choice_rewards"].insert(0, dict(entity_id=200+i, card_type="BATTLEGROUND_QUEST_REWARD",
                                                 card_id=option["reward"]["id"]))
        data["choices"].append(dict(entity_id=100+i, card_id=option["id"], tags=tags, position=i+1,
                                    tier=0, card_type="HERO" if kind == 2 else "SPELL"))

    snapshot = projector.build_public(reader, data, now=1)
    view = snapshot["view"]
    assert view["pending"] == kind and view["global"]["hero_select"] == 0
    assert Geometry.family(None, snapshot) == ("quest" if kind == 7 else "discover")
    bindings = bind_actions(snapshot)
    assert [b.action for b in bindings] == np.flatnonzero(np.frombuffer(game.legal_mask(0), "u1")).tolist()
    assert [b.source for b in bindings] == [c["entity_id"] for c in data["choices"]]
    vocab = {tg.card_info(i)[0]: i for i in range(1, tg.N_CARDS)}
    features, cards = encode(view, vocab)
    native_f, native_c = game.observe(0)
    nf, nc = np.frombuffer(native_f, "<f4"), np.frombuffer(native_c, "<i4")
    np.testing.assert_array_equal(cards[50:66], nc[50:66])
    assert cards[4] == nc[4]
    # Global/pending header, board, hand and shop precede the 16 item options.
    layout = dict(tg.layout())
    item_width = layout["ITEM_F"]
    minion_width = layout["MINION_F"]
    start = (layout["GLOBAL_F"] + layout["N_QUESTS"] * layout["QUEST_F"] + layout["PENDING_KINDS"]) + 7*minion_width + 24*item_width
    np.testing.assert_array_equal(features[start:start+16*item_width], nf[start:start+16*item_width])
    if kind == 7:
        data["choice_rewards"].clear()
        data["choices"][0]["tags"].pop("QUEST_PROGRESS_TOTAL")
        missing = projector.build_public(reader, data, now=1)
        assert missing["view"]["choices"][0]["card_id"] is None
        assert missing["approximation"]["fields"]["choices.0.cost"]["value"] == 0
        from legacy_client.live.facts import context_facts
        quest = offer["options"][0]
        state.entities[77] = Entity(77, quest["id"], tags=dict(CONTROLLER="1", ZONE="SECRET",
            TAG_SCRIPT_DATA_ENT_1="78", QUEST_PROGRESS_TOTAL="11", QUEST_PROGRESS="3"))
        state.entities[78] = Entity(78, quest["reward"]["id"], tags=dict(CONTROLLER="1", ZONE="SETASIDE"))
        facts = context_facts(reader, data, projector.info)["view"]
        assert facts["quests"] == [dict(card_id=quest["id"], reward=quest["reward"]["id"], goal=11, progress=3)]
        assert quest["id"] not in facts["secrets"]
        state.entities[78].tags["CONTROLLER"] = "2"
        assert not context_facts(reader, data, projector.info)["view"].get("quests")

@pytest.mark.parametrize("powers, expected", [
    (("TB_BaconShop_HP_054", None), 2),
    ((None, "TB_BaconShop_HP_014"), 2),
    (("TB_BaconShop_HP_065", None), 3),
])
def test_recruit_base_price_follows_the_equipped_power(monkeypatch, powers, expected):
    root = Path(__file__).resolve().parents[1]
    for path in (root / "desktop", root / "tools/live_replay"):
        monkeypatch.syspath_prepend(str(path))
    from legacy_client.live.policy import DesktopPolicy
    state = SimpleNamespace(entities={}, players={}, game_entity=None)
    reader = SimpleNamespace(history_complete=False, state=state)
    data = dict(turn=3, revision=1, local_player_id=1, hand=[], shop=[], board=[], choices=[], controls=[])
    fields = dict(minion_price=3)
    view = dict(power0=powers[0], power1=powers[1], pending=0, hand=[], shop=[], board=[], choices=[])
    view["global"] = fields
    estimates = {"global.minion_price": {"value": 3}}
    DesktopPolicy.__new__(DesktopPolicy).enrich_snapshot(dict(view=view, approximation=dict(fields=estimates)), reader, data)
    assert fields["minion_price"] == expected
    assert ("global.minion_price" in estimates) == (expected == 3)
