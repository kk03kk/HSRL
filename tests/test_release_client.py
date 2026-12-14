import json
from pathlib import Path

import pytest


@pytest.fixture
def bridge(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "desktop"))
    monkeypatch.syspath_prepend(str(root / "tools/live_replay"))
    from legacy_client.live import encoding
    return encoding


def test_hero_deity_follows_witnessed_tribes(bridge, monkeypatch):
    monkeypatch.setattr(bridge, "release_encode", lambda view, vocabulary: view)
    races = {"DEMON", "DRAGON", "ELEMENTAL", "PIRATE", "UNDEAD"}
    view = dict(pending=1, opening_deity=("BGFYM_011", 4, 4),
                lobby_races=[r in races for r in bridge.RACES],
                choices=[{"card_id":"hero1"}, {"card_id":"hero2"}])
    view["global"] = dict.fromkeys(bridge.GLOBAL_FIELD_NAMES, 0)
    assert bridge.encode(view, {})["deity"] is None
    races.remove("DEMON")
    races.add("ABERRATION")
    view["lobby_races"] = [r in races for r in bridge.RACES]
    assert bridge.encode(view, {})["deity"] == "BGFYM_011"


def test_hsrl_turn_budget_and_single_freeze_across_shop_changes(bridge, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from legacy_client.live.contracts import Binding
    from legacy_client.live.controller import Controller
    control = Controller(SimpleNamespace(action_profile="37.2-hsrl"), None, None, tmp_path)
    data = dict(game_id="g", turn=3, shop=[dict(entity_id=1)])
    snap = dict(game_id="g", client=data)
    freeze, end = Binding(2, "freeze"), Binding(0, "end")
    assert control._guarded_bindings(snap, (freeze, end)) == (freeze, end)
    control._note_action(("g", 3), 2)
    data["shop"] = [dict(entity_id=2)]
    assert control._guarded_bindings(snap, (freeze, end)) == (end,)
    control._note_action(("g", 3), 1, steps=148)
    assert control._policy_snapshot(snap)["remaining_actions"] == 1
    control._note_action(("g", 3), 4)
    assert control.budget_expired(data)
    assert not control.budget_expired(dict(data, choices=[{}], local_player_id=1, interaction={"owner":1}))
    control._note_action(("g", 3), 30)
    state = control._policy_snapshot(snap)
    assert (state["used_actions"], state["remaining_actions"], state["action_cap"]) == (151, 0, 150)
    # Capture the actual values sent to the fixed-width model encoder.
    monkeypatch.setattr(bridge, "release_encode", lambda view, vocabulary: view["action_budget"])
    view = dict(pending=0, lobby_races=[False]*len(bridge.RACES), opponents=[], board=[], hand=[], shop=[], choices=[])
    view["global"] = dict.fromkeys(bridge.GLOBAL_FIELD_NAMES, 0)
    assert bridge.encode(view, {}, 1) == {"remaining_actions":1/150, "remaining_freezes":1, "remaining_moves":0}
    assert bridge.encode(view, {}, 0, used=151) == {"remaining_actions":0, "remaining_freezes":1, "remaining_moves":0}
    data["turn"] = 4
    assert control._guarded_bindings(snap, (freeze, end)) == (freeze, end)
    assert control._policy_snapshot(snap)["remaining_actions"] == 150


def test_market_requires_currency_and_all_offered_cards(bridge):
    pytest.importorskip("cv2")
    from PIL import Image, ImageDraw
    from legacy_client.live.choice_ui import market_row

    image = Image.new("RGB", (1000, 625))
    draw = ImageDraw.Draw(image)
    cards = [{"position":i, "entity_id":10+i, "tags":{"BACON_TIMEWARPED":"1"}} for i in range(1,6)]
    for x in (338,419,500,581,662):
        draw.rectangle((x-8,178,x+8,197), fill=(200,30,175))
    assert not market_row(image, {"choices":cards})["visible"]
    draw.rectangle((709,573,727,585), fill=(20,120,230))
    row = market_row(image, {"choices":cards})
    assert row["visible"] and row["entities"] == [11,12,13,14,15]
    assert not market_row(image, {"choices":cards[:-1]})["visible"]


def test_timewarp_drags_from_first_verified_frame_of_remaining_row(bridge):
    pytest.importorskip("cv2")
    from types import SimpleNamespace
    from PIL import Image, ImageDraw
    from legacy_client.live.contracts import Binding, Blocked, execution_stamp
    from legacy_client.live.frame_gate import FrameGate
    from legacy_client.live.pipeline import require_playback_objects

    image = Image.new('RGB', (1000, 625))
    draw = ImageDraw.Draw(image)
    draw.rectangle((709, 573, 727, 585), fill=(20, 120, 230))
    for x in (379, 459, 540):
        draw.rectangle((x - 8, 178, x + 8, 197), fill=(200, 30, 175))
    cards = [dict(entity_id=e, card_id=str(e), position=i,
                  tags=dict(BACON_TIMEWARPED='1', COST='1')) for i, e in enumerate((14, 15), 1)]
    data = dict(phase='choice', turn=9, ready=True, local_player_id=2, gold=1,
                timewarp_menu=True, market_row_entities=[11, 12, 14, 15], choices=cards,
                board=[], hand=[], shop=[], controls=[],
                interaction=dict(owner=2, mode='choice', protocol='server_single', request_id=8,
                                 min_select=1, max_select=1),
                actions=[dict(kind='choose', choice_id=8, source=e, evidence='server_choices') for e in (14, 15)])
    snapshot = dict(game_id='g', view=dict(pending=8, choices=[dict(cost=2), dict(cost=2),
                    dict(cost=1), dict(cost=1)], **{'global': dict(chronum=1)}), client=data,
                    playback_objects={})
    window = SimpleNamespace(dpi=96, token=lambda: 'window')
    gate = FrameGate(SimpleNamespace(capture=lambda: (image, window)),
                     dict(dpi=96, client_size=[1000, 625]), clock=lambda: 1)
    selected = Binding(33, 'choose', source=15, choice_id=8)
    with pytest.raises(Blocked, match='visible Timewarp row'):
        gate.direct_candidate(snapshot, None)
    draw.rectangle((614, 178, 630, 197), fill=(200, 30, 175))
    visual, _ = gate.direct_candidate(snapshot, None)
    snapshot['visual'] = visual
    assert gate.supports_direct(snapshot, None, selected)
    require_playback_objects(snapshot, selected, direct=True)
    admitted = gate.direct_admit(snapshot, None, selected)
    assert admitted['market_drag_source'][0] == pytest.approx(.622)
    assert gate.captures == 2  # one incomplete frame and one complete frame
    assert execution_stamp(snapshot) != execution_stamp({**snapshot, 'client': {**data, 'gold': 2}})
    with pytest.raises(Blocked, match='current server request'):
        gate.direct_admit(snapshot, None, Binding(33, 'choose', source=12, choice_id=8))


def test_acceptance_rejects_target_divergence_and_missing_hero(bridge, tmp_path, monkeypatch):
    from legacy_client.live.acceptance import check_match
    monkeypatch.setattr("legacy_client.live.acceptance.replay_power", lambda *args:
                        dict(verified=2, terminal="LOST", placement="4", unmatched_purchases=[]))

    def write(name, rows):
        (tmp_path / name).write_text("".join(json.dumps(x)+"\n" for x in rows), encoding="utf8")
    base = dict(game_id="game", checkpoint_sha256="model", target=None)
    hero = dict(base, decision_id="hero", kind="choose", turn=0, phase="choice", action=31,
                legal=[30,31], source=104, inferred_view={"pending":1})
    buy = dict(base, decision_id="buy", kind="buy", turn=1, phase="recruit", action=8,
               legal=[0,8], source=218, inferred_view={"pending":0}, pre={"hero":{"entity_id":104}})
    receipts = [dict(event="applied", decision_id=d["decision_id"], action=d["action"], action_kind=d["kind"],
                     source=d["source"], target=None) for d in (hero,buy)]
    write("decisions.jsonl", [hero,buy])
    write("agent-events.jsonl", receipts)
    (tmp_path / "archive-status.json").write_text('{"complete": true}')
    result = dict(game_id="game", model_sha256="model", placement=4, placement_source="stable", terminal_proof="LOST", combat_seen=True)
    assert check_match(tmp_path,result)["passed"]
    for slot in (54, 0, 8):
        write("decisions.jsonl", [hero, dict(buy, binding_conflicts={str(slot): {}})])
        flagged = check_match(tmp_path,result)
        assert not flagged["passed"] and flagged["safe_terminal"] == (slot == 54)
    write("decisions.jsonl", [hero, dict(buy, pre={"hero":{"entity_id":105}})])
    mismatch = check_match(tmp_path,result)
    assert not mismatch["passed"] and not mismatch["safe_terminal"]
    write("decisions.jsonl", [hero,buy])
    write("agent-events.jsonl", [receipts[0], dict(receipts[1],target=999)])
    assert not check_match(tmp_path,result)["passed"]

    power = dict(buy, decision_id="power", kind="hero_power", action=4, legal=[0,4])
    child = dict(power, decision_id="target", parent_decision_id="power", kind="target", role="model", source=999,
                 target=999, action=30, legal=[30])
    write("decisions.jsonl", [hero,power,child])
    write("agent-events.jsonl", [receipts[0],dict(receipts[1], decision_id="power", action_kind="hero_power", action=4, target=999)])
    assert check_match(tmp_path,result)["passed"]
    write("agent-events.jsonl", receipts[1:])
    assert not check_match(tmp_path,result)["passed"]


@pytest.mark.parametrize("source_card", ["BG34_BlackMarket", "BG34_HERO_000p", "BG34_HERO_004p", "BG37_HERO_301p"])
def test_timewarp_second_purchase_preserves_physical_and_model_slots(bridge, source_card):
    from types import SimpleNamespace
    from legacy_client.live.actions import bind_actions
    from legacy_client.live.policy import DesktopPolicy
    policy = DesktopPolicy.__new__(DesktopPolicy)
    policy.deities, policy.card_info, policy.market_rosters = {}, {}, {}
    state = SimpleNamespace(game_entity=1, players={1:2}, entities={
        1:SimpleNamespace(tags={"BACON_ALT_TAVERN_IN_PROGRESS":"1"}),
        2:SimpleNamespace(tags={}), 3:SimpleNamespace(card_id=source_card)})
    reader = SimpleNamespace(state=state, history_complete=True, minion_purchases={}, market_debits={})
    def observation(entities, gold):
        cards = [dict(entity_id=e, card_id=str(e), card_type="SPELL", position=i+1,
                      tags=dict(BACON_TIMEWARPED="1", COST=str(2 if e < 13 else 1),
                                BACON_OVERRIDE_BG_COST=str(2 if e < 13 else 1))) for i,e in enumerate(entities)]
        data = dict(turn=9, gold=gold, local_player_id=1, choices=cards, board=[],shop=[],hand=[],controls=[],
                    interaction=dict(mode="choice",source_entity=3,request_id=4))
        view = dict(pending=2,choices=[{"card_id":str(e)} for e in entities],board=[],hand=[],shop=[])
        view["global"] = {}
        snapshot = dict(game_id="g",client=data,view=view,approximation={"fields":{}},action_profile="37.2-hsrl")
        policy.enrich_snapshot(snapshot,reader,data)
        return snapshot
    initial = observation([11,12,13,14,15],2)
    assert [row["card_id"] for row in initial["view"]["choices"]] == ["11","12","13","14","15"]
    reader.market_debits["3"] = (13,1,100,101)
    second = observation([14,15],1)
    assert second["client"]["market_row_entities"] == [11,12,14,15]
    assert [row["card_id"] for row in second["view"]["choices"]] == ["11","12","14","15"]
    assert [(b.action,b.source) for b in bind_actions(second)] == [(32,14),(33,15)]
    reader.market_debits["4"] = (14,1,120,121)
    from legacy_client.live.contracts import Blocked
    with pytest.raises(Blocked, match="next Timewarp request"):
        observation([14,15],1)


def test_dawn_of_infinite_first_turn_from_recorded_client(bridge):
    import gzip
    from legacy_client.live.actions import bind_actions
    from legacy_client.live.logs import LogReader
    from legacy_client.live.policy import DesktopPolicy

    root = Path(__file__).resolve().parents[1]
    folder = root / "runs/live/client/artifacts/runs/20261208-032813-303431/match-0002"
    powers = list((folder / "session-archives").glob("*/raw/*/Power.log"))
    if not powers:
        pytest.skip("private 16023 opening unavailable")
    with gzip.open(folder / "decisions-full.jsonl.gz", "rt", encoding="utf8") as stream:
        snapshot = next(row["snapshot"] for row in map(json.loads, stream)
                        if row.get("event") == "decision" and row["snapshot"]["client"]["turn"] == 1)
    data = snapshot["client"]
    reader = LogReader(folder)
    reader.state.balanced_async_blocks = True
    anchor = powers[0].stat().st_mtime
    with powers[0].open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            reader.feed(line.rstrip(), anchor=anchor)
            if n == data["log_position"]:
                break
    policy = DesktopPolicy.__new__(DesktopPolicy)
    policy.deities, policy.card_info, policy.market_rosters = {}, {}, {}
    assert snapshot["view"]["pending"] == 2
    policy.enrich_snapshot(snapshot, reader, data)
    view = snapshot["view"]
    assert view["pending"] == 8 and view["global"]["chronum"] == 2
    assert [c["cost"] for c in view["choices"]] == [2, 2, 1, 1, 1]
    assert [(b.action, b.source) for b in bind_actions(snapshot)] == list(zip(range(30, 35), range(255, 260)))


def test_market_receipt_requires_the_same_paid_choice_before_reusing_menu(bridge):
    from types import SimpleNamespace
    from legacy_client.live.verification import verify
    binding = SimpleNamespace(kind='choose', choice_id='4', source=14, target=None,
                              sub_option_id=None, branches=(), targets=())
    d = SimpleNamespace(binding=binding)
    old = dict(game_id='g', revision=1, action_profile='37.2-hsrl',
               client=dict(local_player_id=2, timewarp_menu=True, log_position=100,
                           choices=[dict(entity_id=14, tags={'COST':'1'})]))
    r = dict(kind='choose', source=14, choice_owner=2, block_type='CHOICE:4', complete=True,
             log_position=120)
    new = dict(game_id='g', revision=2, client=dict(interaction={'request_id':'4'},
               choice_sends={'4':(14,110)}, resolutions=[r], market_debits={'4':(14,1,120,124)}))
    assert verify(d,old,new)=='applied'
    for wrong in ((14,1,119,124),(14,1,120,119),(15,1,120,124),(14,2,120,124)):
        new['client']['market_debits']['4'] = wrong
        assert verify(d,old,new)=='pending'
