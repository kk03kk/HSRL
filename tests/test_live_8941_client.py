from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_cold_console_start_can_import_live_runtime(tmp_path):
    """The real button imports policy before constructing its first LiveLog."""
    import subprocess
    import sys

    desktop = Path(__file__).resolve().parents[1] / "desktop"
    code = """
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
import client_match
from threading import Event
runner = SimpleNamespace(stop=Event(), pause=Event(), deployment=SimpleNamespace(root=Path.cwd(), windows={"client_build": "260263"}))
with patch('client_window.installation_build', return_value=runner.deployment.windows["client_build"]), patch.object(client_match, 'ROOT', Path.cwd()):
    # Stop at session construction, after the production imports and before any input.
    class SessionReady(Exception): pass
    with patch.object(client_match, 'SimpleNamespace', side_effect=SessionReady):
        try:
            client_match.play(runner, Path.cwd(), 'model', 1)
        except SessionReady:
            pass
        else:
            raise AssertionError('did not reach live session construction')
"""
    subprocess.run([sys.executable, "-I", "-c", code, str(desktop)], cwd=tmp_path, check=True)


@pytest.fixture(autouse=True)
def desktop_imports(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    for folder in ("desktop", "tools/live_replay"):
        monkeypatch.syspath_prepend(str(root / folder))


def test_reconnect_waits_for_setup_after_success_diagnostic(tmp_path):
    from legacy_client.live.logs import LogReader

    reader = LogReader(tmp_path)
    def network(message):
        reader.feed(message, source='network')
        return reader.connection

    assert network('Network.OnGameServerDisconnectEvent()') == 'disconnected'
    assert network('Network.GotoGameServe()') == 'connecting'
    assert network('Network.OnGameServerConnectEvent() - Connected to game server with error code ERROR_OK') == 'restoring'
    assert network('Network.OnGameServerConnectEvent() - Connected to game server with socket error: Success, Message: Client: Connected') == 'restoring'
    assert network('GameMgr.OnGameSetup()') == 'connected'
    assert network('Network.OnGameServerConnectEvent() - error code ERROR_TIMEOUT') == 'disconnected'
    assert network('GameMgr.OnGameSetup()') == 'disconnected'


def test_first_focus_precedes_model_io_and_ocr_is_reused(tmp_path, monkeypatch):
    from legacy_client.live import policy, startup, vision, windows

    events = []
    window = SimpleNamespace(hwnd=1, pid=2, created=3, exe="game", rect=(0, 0, 10, 10), dpi=96)
    backend = SimpleNamespace(activate=lambda: events.append("focus") or window)
    monkeypatch.setattr(windows, "NativeBackend", lambda *a, **kw: backend)
    monkeypatch.setattr(vision, "AsyncOCR", lambda **kw: events.append("ocr") or object())
    monkeypatch.setattr(policy, "configure_threads", lambda _: None)
    (tmp_path/"Hearthstone.exe").write_bytes(b"test")
    profile = tmp_path/"profile.json"
    profile.write_text(json.dumps(dict(review_state="reviewed", executable_sha256=sha256(b"test").hexdigest())))
    args = SimpleNamespace(profile=profile, game_dir=tmp_path, load_desktop_policy=lambda:
                           events.append("load") or SimpleNamespace(fast_hero_banner=True))
    startup.prepare_input(tmp_path, args, tmp_path/"first")
    startup.prepare_input(tmp_path, args, tmp_path/"second")
    assert events == ["focus", "ocr", "load", "ocr", "focus"]


def test_recent_hand_growth_only_delays_older_hand_drags(monkeypatch,tmp_path):
    from legacy_client.live.contracts import Binding, Blocked
    from legacy_client.live.pipeline import LivePipeline
    pipe=LivePipeline(None,None,None,{},SimpleNamespace(direct_dispatch=True),lambda:None,tmp_path)
    data=dict(game_id='g',turn=10,phase='recruit',hand=[dict(entity_id=i) for i in (1,2,3)])
    snap=dict(game_id='g',client=data,view=dict(pending=0))
    pipe.observe_recruit(data,0.)
    data['hand'].append(dict(entity_id=4))
    pipe.observe_recruit(data,1.)
    monkeypatch.setattr('legacy_client.live.pipeline.time.monotonic',lambda:1.45)
    old=Binding(54,'play',source=2)
    with pytest.raises(Blocked,match='existing hand'):
        pipe.check_recruit_timing(snap,old)
    pipe.check_recruit_timing(snap,Binding(70,'play',source=4))
    pipe.check_recruit_timing(snap,Binding(1,'refresh'))
    monkeypatch.setattr('legacy_client.live.pipeline.time.monotonic',lambda:1.76)
    pipe.check_recruit_timing(snap,old)
    data['hand'].extend([dict(entity_id=5),dict(entity_id=6)])
    pipe.observe_recruit(data,2.)
    outer=Binding(86,'play',source=6)
    monkeypatch.setattr('legacy_client.live.pipeline.time.monotonic',lambda:2.92)
    with pytest.raises(Blocked,match='outer hand'):
        pipe.check_recruit_timing(snap,outer)
    pipe.check_recruit_timing(snap,old)
    monkeypatch.setattr('legacy_client.live.pipeline.time.monotonic',lambda:3.16)
    pipe.check_recruit_timing(snap,outer)


def test_targeted_board_activation_waits_for_slots_and_releases_before_moving(monkeypatch,tmp_path):
    from dataclasses import replace
    from legacy_client.live.adaptive import direct_target_choice
    from legacy_client.live.contracts import Binding, Blocked
    from legacy_client.live.pipeline import LivePipeline
    from legacy_client.live.practical import PracticalGeometry

    clock=[0.]
    monkeypatch.setattr('legacy_client.live.pipeline.time.monotonic',lambda:clock[0])
    pipeline=LivePipeline(None,None,None,{},SimpleNamespace(direct_dispatch=True),lambda:None,tmp_path)
    data=dict(game_id='g',turn=1,phase='recruit',hand=[],board=[dict(entity_id=5)])
    snap=dict(game_id='g',client=data,view=dict(pending=0),
              options=[dict(id=9,entity=6,error='NONE',targets=[5])])
    b=Binding(27,'activate',source=6,option_id=9,targets=(5,))
    pipeline.observe_recruit(data,clock[0])
    with pytest.raises(Blocked,match='first recruit'):pipeline.check_recruit_timing(snap,b)
    clock[0]=.86
    with pytest.raises(Blocked,match='first recruit'):pipeline.check_recruit_timing(snap,b)
    clock[0]=pipeline.FIRST_ACTIVATION_GRACE
    data['board'].append(dict(entity_id=6))
    pipeline.observe_recruit(data,clock[0])
    with pytest.raises(Blocked,match='settle on board'):pipeline.check_recruit_timing(snap,b)
    clock[0]+=pipeline.BOARD_ACTIVATION_GRACE+.01
    pipeline.check_recruit_timing(snap,b)
    assert direct_target_choice(snap,b,hero_powers=True)
    assert not direct_target_choice(snap,replace(b,option_id=10),hero_powers=True)
    geometry=PracticalGeometry(json.loads((Path(__file__).resolve().parents[1]/'desktop/legacy_client/258741.json').read_bytes()))
    monkeypatch.setattr(geometry,'locations',lambda _:({'entity:5':(.4,.5),'entity:6':(.6,.5)},{}))
    d=SimpleNamespace(binding=replace(b,target=5))
    assert geometry.plan(d,snap)==[('click',[.6,.5]),('move_pointer',[.30,.42])]


def test_lobby_scene_can_invalidate_start_even_when_its_label_survives():
    from legacy_client.live.lobby import LobbyAction, LobbyFlow
    from legacy_client.live.startup import reverify_control

    def row(text, point):
        return dict(text=text, confidence=.99, point=point)

    rows = [row("酒馆战棋", (.50, .08)), row("开始", (.81, .80))]
    searching = [*rows, row("正在匹配", (.5, .5))]
    action = LobbyAction("start", (.805, .80))
    assert reverify_control(None, None, action, recognized=rows) == (.81, .80)
    assert reverify_control(None, None, action, recognized=searching) is None
    flow = LobbyFlow()
    assert flow.inspect(rows, "game", 1.) is None
    assert flow.inspect(searching, "game", 1.3) is None
    assert flow.inspect(rows, "game", 1.6) is None
    assert flow.inspect(rows, "game", 6.2).kind == "start"


def test_external_activation_needs_its_exact_completed_root(tmp_path):
    from legacy_client.live.contracts import Binding, Decision
    from legacy_client.live.controller import Controller
    controller=Controller(SimpleNamespace(),None,None,tmp_path,practical=True)
    b=Binding(27,'activate',source=56,option_id=9,targets=(57,58))
    d=Decision('g',1,'stamp',27,b,'policy','scores')
    before=dict(game_id='g',client=dict(local_player_id=5,log_position=80))
    controller.pending=(d,before,0)
    submission=dict(owner=5,source=56,target=57,option_id=9,sub_option_id=-1,log_position=82)
    r=dict(kind='activate',complete=True,block_type='PLAY',source=56,target=57,
           started_at_log_position=83,log_position=86,submission=submission)
    def retire(receipt):
        return controller.retire_resolved_activation(dict(game_id='g',client=dict(local_player_id=5,
                    log_position=90,resolutions=[receipt])))
    for receipt in (dict(r,complete=False),dict(r,target=59),dict(r,submission=dict(submission,owner=2)),
                    dict(r,submission=dict(submission,option_id=8))):
        assert not retire(receipt) and controller.pending
    assert retire(r) and not controller.pending
    archive=next((tmp_path/'retired-activations').glob('*.json'))
    assert json.loads(archive.read_bytes())['model_choice_applied'] is False


def test_target_item_matches_native_slot_and_preserves_click_identity():
    from legacy_client.live.contracts import Binding, Decision
    from legacy_client.live.interactions import target_snapshot

    def card(eid, cid):
        return dict(entity_id=eid, card_id=cid, card_type="MINION")

    hand, shop, hero = card(1, "hand"), card(2, "shop"), card(3, "hero")
    data = dict(turn=4, local_player_id=1, shop=[shop], board=[], hand=[hand], controls=[card(10, "power")])
    view = dict(board=[], shop=[dict(card_id="shop", purchase_resource="health", cost=3)],
                hand=[dict(card_id="hand", locked=1, held_gold=12, spell_bonus=3)])
    b = Binding(4, "hero_power", source=10, option_id=9, targets=(1, 2, 3))
    original = dict(game_id="g", client=data, view=view, target_heroes=[hero],
                    options=[dict(entity=10, id=9, error="NONE", targets=b.targets)])
    d = Decision("g", 1, "p", 4, b, "weights", "logits")
    stage = target_snapshot(original, (d, original, 0), {"target_open": True}, allow_public_hero=True)
    items = stage["view"]["choices"]
    assert [c["entity_id"] for c in stage["client"]["choices"]] == [2, 1, 3]
    assert items[0]["cost"] == 0 and "purchase_resource" not in items[0]
    assert (items[1]["locked"], items[1]["held_gold"], items[1]["spell_bonus"]) == (1, 12, 3)
    assert items[2]["card_only"] and items[2]["card_id"] is None
    assert original["view"]["shop"][0]["purchase_resource"] == "health"


def test_end_and_freeze_require_matching_public_transitions():
    from legacy_client.live.contracts import Binding
    from legacy_client.live.verification import verify

    def state(ids, flags, **overrides):
        data = dict(turn=3, phase="recruit", local_player_id=1, log_position=1,
                    shop=[dict(entity_id=k, tags=dict(FROZEN=v)) for k, v in zip(ids, flags)])
        return dict(game_id="g", revision=overrides.pop("revision", 1), client={**data, **overrides})

    end = SimpleNamespace(binding=Binding(0, "end"))
    before = state([1, 2], ["0", "0"])
    for changes in (dict(turn=None), dict(turn=2, phase="combat"), dict(turn=4, local_player_id=2)):
        assert verify(end, before, state([], [], **changes)) == "pending"
    assert verify(end, before, state([], [], phase="combat")) == "applied"
    freeze = SimpleNamespace(binding=Binding(2, "freeze", source=8))
    receipt = dict(kind="freeze", source=8, complete=True, log_position=3)
    def frozen(ids, flags):
        return verify(freeze, before, state(ids, flags, revision=2, resolutions=[receipt]))
    assert frozen([3], ["1"]) == "pending"
    assert frozen([2, 1], ["0", "0"]) == "pending"
    assert frozen([2, 1], ["1", "1"]) == "applied"


def test_final_policy_view_uses_current_inventory_and_lobby(monkeypatch):
    from legacy_client.live import policy

    player = SimpleNamespace(tags={"BACON_FREE_REFRESH_COUNT": "2", "BACON_OLD_GOD_ATTACK": "4",
                                   "BACON_OLD_GOD_HEALTH": "5"})
    reader = SimpleNamespace(state=SimpleNamespace(players={1: 11}, game_entity=3, entities={11: player}),
                             public_observation=SimpleNamespace(revision=4), history_complete=True,
                             minion_purchases={})
    data = dict(game_id="g", turn=2, local_player_id=1, revision=4, options_pending=True,
                board=[], shop=[], hand=[], choices=[], controls=[
                    dict(card_id="Bacon_Free_Refresh_Player_Ench", controller=1, zone="PLAY",
                         tags={"BACON_FREE_REFRESH_COUNT": "1"})])
    snapshot = dict(view=dict(pending=0, lobby_races=[0]*11, board=[], shop=[], hand=[], choices=[]),
                    approximation=dict(fields={}))
    snapshot["view"]["global"] = dict(deity_present=0, free_refreshes=1)
    monkeypatch.setattr(policy, "recruit_fields", lambda *_: (dict(free_refreshes=2, has_deity=1,
                                                                    deity_attack=4, deity_health=5), {}, []))
    bridge = policy.DesktopPolicy.__new__(policy.DesktopPolicy)
    bridge.enrich_snapshot(snapshot, reader, data)
    fields = snapshot["view"]["global"]
    assert fields["free_refreshes"] == 1 and fields["deity_present"] == 0
    assert "gold_spent_turn" not in fields


def test_client_freeze_submission_counts_without_model_attribution(tmp_path):
    from legacy_client.live.logs import LogReader

    reader = LogReader(tmp_path, 2)
    state = reader.state
    card = state.entity(77)
    card.card_id = "TB_BaconShopLockAll_Button"
    card.tags.update(CONTROLLER="2", ZONE="PLAY")
    state.options_turn = 4
    state.options = [dict(id=7, entity=77, error="NONE")]
    def send(option):
        reader.feed(f"D 01:00:00.000 GameState.SendOption() - selectedOption={option} "
                    "selectedSubOption=-1 selectedTarget=0 selectedPosition=0", anchor=1796600000.)
    send(8)
    assert not reader.freeze_submitted_turns
    send(7)
    assert reader.freeze_submitted_turns == {4}
    assert not state.resolutions
    state.options_turn = 5
    card.tags["CONTROLLER"] = "1"
    send(7)
    assert reader.freeze_submitted_turns == {4}


def test_pointer_skips_idle_corner_for_next_click_and_respects_held_mouse():
    from legacy_client.live.timing import RAPID
    from legacy_client.live.windows import NativeBackend

    native = NativeBackend.__new__(NativeBackend)
    native.window = lambda: SimpleNamespace(hwnd=1, rect=(0,0,101,101), token=lambda: "game")
    native.stopped = lambda: False
    native.u = SimpleNamespace(GetAsyncKeyState=lambda k: 0, GetAncestor=lambda *a: 1, WindowFromPoint=lambda *a: 1)
    native.clock = lambda: 2.
    sleeps = []
    native.sleep = sleeps.append
    native._check = lambda token: None
    native.timing = RAPID
    native.degraded_gestures = {"click"}
    native.deferred_park = ("game", (96,91))
    native.pointer_ready_at = 2.05
    native.held = False
    events = []
    native._event = lambda flags, point=None, *a, **kw: events.append((flags,point))
    native.execute([("click", (.4,.6))], dict(visual=dict(window_token="game")))
    assert (0,(96,91)) not in events and sleeps[0] == pytest.approx(.05)
    assert not native.degraded_gestures
    native.u.GetAsyncKeyState = lambda k: 0x8000 if k == 1 else 0
    assert not native._neutral("game",(0,0,101,101))
    assert (0,(96,91)) not in events


@pytest.mark.parametrize("free_margin", [True, False])
def test_hero_click_leaves_hover_when_default_corner_is_occluded(free_margin):
    from legacy_client.live.timing import RAPID
    from legacy_client.live.windows import NativeBackend

    native = NativeBackend.__new__(NativeBackend)
    native.window = lambda: SimpleNamespace(hwnd=1, rect=(0,0,101,101), token=lambda: "game")
    allowed = {(40,39), (4,91)} if free_margin else {(40,39)}
    native.u = SimpleNamespace(GetAsyncKeyState=lambda _: 0, GetAncestor=lambda hwnd,_: hwnd,
                               WindowFromPoint=lambda p: 1 if (p.x,p.y) in allowed else 2)
    native.optional_pointer_park = True
    native.deferred_park = None
    native.clock = lambda: 2.
    native.pointer_ready_at = 0.
    native.sleep = lambda _: None
    native.timing = RAPID
    native.stopped = lambda: False
    native._check = lambda _: None
    events = []
    native._event = lambda flags, point=None, *a, **kw: events.append((flags,point))
    native.execute([("click",(.4,.39)), ("move_pointer",(.96,.91))],
                   dict(visual=dict(window_token="game",phase="hero",hero_choice_hit=(.4,.39))))
    native.clock = lambda: 3.
    native.service_pointer()
    assert [flags for flags,_ in events if flags] == [2,4]
    assert events[-1] == ((0,(4,91)) if free_margin else (4,None))


def test_owned_branch_uses_first_complete_row_and_rejects_disabled_target(monkeypatch):
    from legacy_client.live import frame_gate, branch_ui
    from legacy_client.live.contracts import Binding, Blocked
    window = SimpleNamespace(token=lambda: "window", dpi=96)
    image = SimpleNamespace(size=(160, 90))
    gate = frame_gate.FrameGate(SimpleNamespace(capture=lambda: (image, window)),
                               dict(client_size=[160, 90], dpi=96))
    d = SimpleNamespace(game_id="g", stamp="s", binding=Binding(
        46, "play", source=17, branches=((18, 0, "NONE", ()), (19, 1, "NONE", ()))))
    pending = (d, {"client": {"turn": 7}}, 0)
    data = dict(game_id="g", turn=7, phase="recruit", local_player_id=1,
                interaction=dict(mode="branch", owner=1, source_entity=17,
                                 request_id="branch:s", authority="pinned_server_subOptions"))
    snap = dict(game_id="g", client=data, view=dict(pending=3))
    binding = Binding(30, "branch", source=18, sub_option_id=0)
    row = dict(visible=True, entities=[18, 19], selectable=[True, True], boxes=[(), ()])
    monkeypatch.setattr(branch_ui, "Occlusion", lambda *_: object())
    monkeypatch.setattr(frame_gate, "interpret_frame", lambda *_: dict(phase="recruit", branch_ui=row))
    assert gate._observe(snap, pending, binding, revalidate=True)[0]["admitted"]
    assert gate.branch_press_frame[1] is image
    row["selectable"][0] = False
    with pytest.raises(Blocked, match="not visibly enabled"):
        gate._observe(snap, pending, binding, revalidate=True)


def test_hammer_uses_displayed_gain_and_witnessed_modules():
    from legacy_client.live.policy import hammer_features
    tags = {"TAG_SCRIPT_DATA_NUM_1": "8", "TAG_SCRIPT_DATA_NUM_2": "8"}
    module = SimpleNamespace(card_id="BG37_019_G", tags=tags)
    assert hammer_features("BG37_019", tags, [module, None]) == (1, .8, 0, 1, 1, .8)
    assert hammer_features("other", tags, []) == (0,) * 6
