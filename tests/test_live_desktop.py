import hashlib
import json
import os
from pathlib import Path

import pytest


def test_trace_golden_flag_matches_public_premium_tag(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client import trace_schema

    for premium, expected in (("1", True), (1, True), ("0", False), (0, False), (None, False)):
        raw = dict(card_id="BG37_019_G", attack=27, health=27, tags={"PREMIUM": premium})
        assert trace_schema.card(raw)["golden"] is expected
        assert trace_schema.board_signature({"board": [raw]}) == [f"BG37_019_G:27:27:{int(expected)}:"]
        assert trace_schema.card(dict(raw, golden=False))["golden"] is False


def test_mean_policy_requires_inference_only_lineage(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "desktop"))
    monkeypatch.syspath_prepend(str(root / "tools/live_replay"))
    from release_deployment import mean_policy_state

    spec = dict(mean_name="mean", sources_sha256="manifest", training_engine="train")
    meta = dict(name="mean", sources="manifest", source="train", policy_only=True)
    state = dict(model={"weight": 42}, meta=meta)
    assert mean_policy_state(state, spec) is state["model"]
    for change in (dict(source="other"), dict(sources="wrong"), dict(name="old"),
                   dict(policy_only=False), dict(policy_only=1)):
        with pytest.raises(ValueError):
            mean_policy_state(dict(state, meta=dict(meta, **change)), spec)
    with pytest.raises(ValueError):
        mean_policy_state(dict(state, iteration=1), spec)


@pytest.mark.parametrize("start_latest", [False, True])
def test_lobby_after_spectating_requires_fresh_player_game(monkeypatch, tmp_path, start_latest):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "desktop"))
    monkeypatch.syspath_prepend(str(root / "tools/live_replay"))
    from legacy_client.live.contracts import Blocked
    from legacy_client.live.logs import LogReader
    from legacy_client.live.startup import lobby_context

    session = tmp_path / "Logs/Hearthstone_2026_12_07_19_21_58"
    session.mkdir(parents=True)
    power = session / "Power.log"
    create = "D 19:23:11.0000000 GameState.DebugPrintPower() - CREATE_GAME\n"
    def banner(event):
        return f"D 19:23:10.0000000 ================== {event} ==================\n"

    power.write_text(banner("Begin Spectating 1st player") + create, encoding="utf-8")
    reader = LogReader(tmp_path)
    reader.start_latest = start_latest
    with pytest.raises(Blocked, match="正在观战"):
        lobby_context(reader, tmp_path)
    assert not reader.history_complete
    with power.open("a", encoding="utf-8") as stream:
        stream.write(banner("End Spectator Game"))
    with pytest.raises(Blocked, match="正在观战"):
        lobby_context(reader, tmp_path)

    with power.open("a", encoding="utf-8") as stream:
        stream.write(banner("End Spectator Mode"))
    lobby = lobby_context(reader, tmp_path)
    assert lobby["power_status"] == "spectator_mode_ended"
    assert not (lobby["active"] or lobby["completed"] or reader.history_complete)
    with power.open("a", encoding="utf-8") as stream:
        stream.write(create)
    lobby_context(reader, tmp_path)
    assert reader.history_complete and not reader.spectating
    fresh = LogReader(tmp_path)
    fresh.start_latest = start_latest
    lobby_context(fresh, tmp_path)
    assert fresh.history_complete and not fresh.spectating


@pytest.mark.parametrize("status", ["spectator_mode_ended", "present"])
def test_prior_input_needs_idle_newer_session_and_current_log(monkeypatch, tmp_path, status):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))
    from legacy_client.live.startup import prior_session_input, retire_prior_session_input

    state = tmp_path / "artifacts/runs/live-state"
    state.mkdir(parents=True)
    pending = state / "inflight.json"
    old_id = "Hearthstone_2026_12_07_16_16_19:game@123:1:power-1"
    record = json.dumps({"decision": {"game_id": old_id}}).encode()
    pending.write_bytes(record)
    session = tmp_path / "Logs/Hearthstone_2026_12_07_19_21_58"
    session.mkdir(parents=True)
    power = session / "Power.log"
    power.write_bytes(b"completed history\n")
    stat = power.stat()
    loading = session / "LoadingScreen.log"
    ctx = dict(power_status=status, active=False, rebuilding=False, signature=(str(power),),
               completed=status=="present", closed_game={"game_id": session.name + ":game@456:1:power-1"},
               idle_power_version=(stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns))
    assert prior_session_input(tmp_path, tmp_path, ctx) is None
    loading.write_text("LoadingScreen.OnSceneLoaded() - prevMode=HUB currMode=BACON\n")
    assert prior_session_input(tmp_path, tmp_path, dict(ctx, active=True)) is None
    assert prior_session_input(tmp_path, tmp_path, dict(ctx, idle_power_version=None)) is None
    assert prior_session_input(tmp_path, tmp_path, dict(ctx, power_status="present", completed=False)) is None
    pending.write_text(json.dumps({"decision": {"game_id": ctx["closed_game"]["game_id"]}}))
    assert prior_session_input(tmp_path, tmp_path, ctx) is None
    pending.write_bytes(record)
    proof = prior_session_input(tmp_path, tmp_path, ctx)
    assert proof["new_power"] == ("completed_game" if ctx["completed"] else "spectator_mode_ended")
    (tmp_path / "startup").mkdir()
    archived = retire_prior_session_input(tmp_path, tmp_path, ctx, proof, tmp_path)
    assert archived.read_bytes() == record and not pending.exists()


def test_slow_ocr_accepts_only_consecutive_completed_result_frames(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.lobby import LobbyAction, LobbyFlow, screen_hint
    from legacy_client.live.contracts import Blocked

    rows = [dict(text="第一名！！", point=(.50, .61), confidence=.99)]
    assert screen_hint(rows)
    flow = LobbyFlow()
    with pytest.raises(Blocked):
        flow.inspect(rows, "window", 0., completed_gameplay=False)
    assert flow.inspect(rows, "window", 1., completed_gameplay=True) is None
    assert flow.inspect([], "window", 5., completed_gameplay=True) is None
    assert flow.inspect(rows, "window", 11., completed_gameplay=True) is None
    assert flow.inspect(rows, "window", 18., completed_gameplay=True) == LobbyAction("dismiss_result", (.50, .61))


def test_result_fade_waits_for_two_lobby_observations(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.lobby import LobbyAction, LobbyFlow

    flow = LobbyFlow()
    flow.commit(LobbyAction("dismiss_result", (.50, .61)), 0.)
    assert flow.inspect([], "same-window", 14., completed_gameplay=True) is None
    rows = [dict(text="酒馆战棋", point=(.38, .05), confidence=.98),
            dict(text="开始", point=(.79, .80), confidence=.99)]
    assert flow.inspect(rows, "same-window", 15., completed_gameplay=True) is None
    assert flow.inspect(rows, "same-window", 16., completed_gameplay=True) == LobbyAction("start", (.79, .80))


def test_return_to_lobby_rechecks_result_after_operator_releases_mouse(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from PIL import Image
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import InputNotSent, OperatorInputActive
    from legacy_client.live.startup import wait_for_match

    now = [0.]
    attempts = []
    result = [dict(text="第七名", point=[.50, .61], confidence=.99)]
    lobby = [dict(text="酒馆战棋", point=[.38, .05], confidence=.98),
             dict(text="开始", point=[.79, .80], confidence=.99)]
    frame = Image.new("RGB", (64, 48))
    window = SimpleNamespace(dpi=96, token=lambda: "same-window")
    hand_probe = object()
    backend = SimpleNamespace(stopped=lambda: False, capture=lambda: (frame, window), locate_hand_press=hand_probe)

    def execute(plan, snapshot):
        assert backend.locate_hand_press is None
        assert plan[0] == ("click", [.50, .61])
        attempts.append(now[0])
        if len(attempts) == 1:
            raise InputNotSent("cancelled before press") from OperatorInputActive("mouse held")
        backend.pre_press(snapshot)

    backend.execute = execute
    args = SimpleNamespace(game_dir=tmp_path, player_id=None)
    game = dict(active=False, completed=True, signature="complete", rebuilding=False, closed_game={"id": 1})
    wait_for_match(tmp_path, args, backend, dict(client_size=[64, 48], dpi=96), tmp_path,
                   clock=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
                   context=lambda: game, ocr=SimpleNamespace(locate=lambda _: result if len(attempts)<2 else lobby),
                   return_lobby=True)
    assert len(attempts) == 2 and attempts[1] - attempts[0] >= .5
    assert backend.locate_hand_press is hand_probe
    assert json.loads((tmp_path / 'startup/queue-report.json').read_bytes()) == dict(status="lobby_ready", inputs_sent=1)


def test_placement_reads_late_same_match_correction(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live import runtime
    from types import SimpleNamespace

    now = [0.0]
    monkeypatch.setattr(runtime.time, 'monotonic', lambda: now[0])

    def advance(seconds):
        now[0] += seconds

    def snapshot():
        rank = '4' if now[0] < .58 else '3'
        return {'game_id': 'last-match', 'hero': {'tags': {'PLAYER_LEADERBOARD_PLACE': rank}}}

    assert runtime.settle_placement(SimpleNamespace(poll=snapshot), snapshot(), sleep=advance) == ('3', 'stable')


def test_live_policy_bridge_uses_the_local_model_roster(monkeypatch, tmp_path):
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    monkeypatch.syspath_prepend(str(root / 'tools/live_replay'))
    from release_deployment import OfficialDeployment
    from legacy_client.live.policy import DesktopPolicy

    roster = {"V1.1": {"sha256": "local-v1.1"}, "V1.0": {"sha256": "local-v1.0"}}
    deployment = OfficialDeployment(tmp_path, {}, {"roster": {"B24-P6": {"sha256": "release"}}},
                                    {"roster": roster})
    log = SimpleNamespace(index={}, definitions=[], deities={})
    for name, spec in roster.items():
        policy = SimpleNamespace(name=name, engine=SimpleNamespace(OBS_FLOATS=4127))
        bridge = DesktopPolicy(policy, deployment, log)
        assert (bridge.policy_id, bridge.sha) == (name, spec["sha256"])


def test_minion_insertion_still_checks_both_neighbors_if_drop_area_is_animated(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.frame_gate import FrameGate, dependency_regions
    from legacy_client.live import target_ui

    geometry = SimpleNamespace(
        plan=lambda *_: [('drag', (.45, .92), (.51, .53))],
        locations=lambda _: ({'entity:7': (.47, .53), 'entity:8': (.55, .53)}, {}),
    )
    binding = SimpleNamespace(kind='play', action=32, target=None, position=1,
                              source=9, targets=[], branches=[])
    snapshot = {'game_id': 'test', 'revision': 12, 'view': {'pending': 0}, 'client': {
        'board': [{'entity_id': 7}, {'entity_id': 8}],
        'hand': [{'entity_id': 9, 'card_type': 'MINION'}],
    }}
    # The production stamp only supplies an opaque identifier to the geometry plan.
    monkeypatch.setattr('legacy_client.live.contracts.state_stamp', lambda _: 'test-stamp')
    monkeypatch.setattr(target_ui, 'board_body', lambda _image, point: round(point[0] * 1000))
    gate = FrameGate(None, {})
    gate.geometry = geometry
    pose = gate.board_action_pose(None, snapshot, binding)
    assert pose == ((7, 8), 470, 550)
    regular = dependency_regions({}, snapshot, binding, action_local=True, geometry=geometry)
    anchored = dependency_regions({}, snapshot, binding, action_local=True, geometry=geometry, board_anchored=True)
    assert len(regular) == len(anchored) + 1
    assert regular[:2] + regular[3:] == anchored
    monkeypatch.setattr(target_ui, 'board_body', lambda _image, point: 470 if point[0] < .5 else None)
    assert gate.board_action_pose(None, snapshot, binding) is None


def test_targeted_activation_recovers_after_two_proven_missed_clicks(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import Binding, Decision
    from legacy_client.live.controller import Controller

    now = [0.]
    control = Controller(SimpleNamespace(action_profile='37.2-hsrl'), None, None, tmp_path,
                         clock=lambda: now[0], practical=True)
    activate = Binding(28, 'activate', source=16810, option_id=7, targets=(16774, 16795, 16817))
    end = Binding(0, 'end')
    for cursor in (438604, 438612):
        before = {'game_id': 'test', 'client': {'turn': 14, 'log_position': cursor, 'local_player_id': 7,
                  'client_submission_position': 437999, 'board': [{'entity_id': 16810}]}}
        control.pending = (Decision('test', cursor, str(cursor), 28, activate, 'model', 'ckpt'), before, now[0])
        control.halted = 'input interrupted; delivery unknown'
        now[0] += 3.
        assert control.unsent_reconciliation(before) is None
        arrow = {**before, 'visual': {'local_targeting_arrow': True, 'observed_at': now[0]}}
        assert control.unsent_reconciliation(arrow) is None
        idle = {**before, 'visual': {'local_targeting_arrow': False, 'observed_at': now[0]}}
        assert control.unsent_reconciliation(idle) is None
        now[0] += .15
        idle['visual']['observed_at'] = now[0]
        assert control.unsent_reconciliation(idle) is True
        assert control.halted is None
    assert control._guarded_bindings(before, (activate, end)) == (activate, end)
    next_turn = {**before, 'client': {**before['client'], 'turn': 15}}
    assert control._guarded_bindings(next_turn, (activate, end)) == (activate, end)


@pytest.mark.parametrize('zone', ['board', 'shop'])
def test_targeted_hero_power_scores_legal_entities_then_dispatches(monkeypatch, tmp_path, zone):
    pytest.importorskip('cv2')
    from dataclasses import replace
    from types import SimpleNamespace
    from PIL import Image, ImageDraw
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools/live_replay'))
    from legacy_client.live.contracts import Binding, Blocked, Decision
    from legacy_client.live.controller import Controller
    from legacy_client.live.adaptive import direct_target_choice, prospective_target
    from legacy_client.live.actions import bind_actions
    from legacy_client.live.frame_gate import FrameGate
    from legacy_client.live.interactions import target_snapshot
    from legacy_client.live.pipeline import require_playback_objects
    from legacy_client.live.practical import PracticalGeometry

    card_ids = ['BG26_174', 'BG28_590']
    cards = [dict(entity_id=e, card_id=c, position=i) for i, (e, c) in enumerate(zip((27, 29), card_ids), 1)]
    options = [dict(id=1, entity=165, error='NONE', targets=(27, 29))]
    source = Binding(4, 'hero_power', source=165, option_id=1, targets=(27, 29))
    root = Decision('g', 1, 'power', 4, source, 'model', 'ckpt')
    data = dict(game_id='g', phase='recruit', turn=4, local_player_id=3, gold=1, hand=[],
                choices=[], board=[], shop=[], log_position=300, client_submission_position=295,
                controls=[dict(entity_id=165, card_id='TB_BaconShop_HP_068')])
    data[zone] = cards
    view = dict(pending=0, board=[], shop=[], hand=[], power_entities=[165])
    view[zone] = [dict(card_id=c) for c in card_ids]
    before = dict(game_id='g', revision=1, client=data, view=view, options=options, approximation={},
                  action_profile='37.2-hsrl')

    geometry_points = {'control:hero_power': (.606, .77), 'entity:29': (.54, .30)}
    geometry = PracticalGeometry.__new__(PracticalGeometry)
    monkeypatch.setattr(geometry, 'locations', lambda _: (geometry_points, {}))
    assert direct_target_choice(before, source, hero_powers=True)
    assert not direct_target_choice(before, source, hero_powers=False)
    context = prospective_target(before, root)
    assert [b.target for b in bind_actions(context)] == [27, 29]
    selected = replace(root, binding=replace(source, target=29))
    assert geometry.plan(selected, before) == [('drag', [.606, .77], [.54, .30])]
    assert Controller._transaction_steps(selected.binding, False, False) == 2
    require_playback_objects({**before, 'playback_objects': {zone: {'ready': True}}}, selected.binding, direct=True)
    with pytest.raises(Blocked, match='not in the authorized option'):
        geometry.plan(replace(root, binding=replace(source, target=30)), before)
    with pytest.raises(Blocked, match='authorization changed'):
        prospective_target({**before, 'options': []}, root)
    assert geometry.plan(root, before)[-1] == ('move_pointer', [.84, .42])
    image = Image.new('RGB', (1000, 625))
    draw = ImageDraw.Draw(image)
    window = SimpleNamespace(dpi=96, token=lambda: 'window')
    gate = FrameGate(SimpleNamespace(capture=lambda: (image, window)),
                     dict(dpi=96, client_size=[1000, 625], layouts=[]), clock=lambda: 5.)
    pending = root, before, 0.
    idle, _ = gate.direct_candidate(before, pending)
    assert idle['target_open'] is False
    for x, y in ((645, 447), (688, 409), (731, 371), (774, 333), (817, 295)):
        draw.rectangle((x - 16, y - 12, x + 16, y + 12), fill=(255, 13, 12))
    visual, _ = gate.direct_candidate(before, pending)
    assert visual['target_open'] is True
    stage = {**target_snapshot(before, pending, visual), 'visual': visual}
    stage['playback_objects'] = {zone: {'ready': True}}
    # Once a target is chosen, even an expired arrow frame must not cancel
    # the click. This backend deliberately has no image capture interface.
    from legacy_client.live.pipeline import LivePipeline
    blind_gate = FrameGate(SimpleNamespace(window=lambda: SimpleNamespace(
        dpi=96, rect=(0, 0, 1000, 625), token=lambda: 'window')), gate.profile)
    blind_gate.geometry = geometry
    chosen = bind_actions(stage)[1]
    admission = blind_gate.direct_admit({**stage, 'visual': {'observed_at': -100}}, pending, chosen)
    assert admission['activation_target_hit'] == geometry_points['entity:29']
    LivePipeline.pre_press(None, {**stage, 'visual': admission})
    calls = []
    def decide(snapshot, bindings):
        calls.append((snapshot['view']['pending'], [b.target for b in bindings]))
        selected = bindings[1]
        assert gate.supports_direct(snapshot, pending, selected)
        require_playback_objects(snapshot, selected, direct=True)
        return Decision('g', 1, 'target', selected.action, selected, 'model', 'ckpt')

    fake = SimpleNamespace(action_profile='37.2-hsrl', direct_dispatch=True, decide=decide)
    worker = Controller(fake, geometry, None, tmp_path, clock=lambda: 5., practical=True)
    worker.pending = pending
    worker.direct_released = 0.
    # A failed opening still has the existing bounded retry path. One quiet
    # frame alone is insufficient to infer that the targeting UI never opened.
    assert worker.unresolved_minion_preview(root, before, {**before, 'visual': idle})
    quiet = {**idle, 'observed_at': idle['observed_at'] + .15}
    assert not worker.unresolved_minion_preview(root, before, {**before, 'visual': quiet})
    monkeypatch.setattr('legacy_client.live.controller.verify', lambda *a, **kw: 'pending')
    sent = []
    monkeypatch.setattr(worker, '_execute', lambda plan, *a, **kw: sent.append(plan[0]))
    assert not worker.recover_direct_miss(stage)
    assert worker.poll_pending(stage) == 'target_sent'
    assert calls == [(4, [27, 29])]
    assert sent == [('click', [.54, .30])]
    assert worker.pending[0].binding.target == 29
    with pytest.raises(Blocked, match='authorization changed'):
        target_snapshot({**before, 'options': []}, pending, visual)

    # A submitted direct drag and a drag which only opened the Unity targeting
    # cursor have identical geometry. Only the latter can receive a repair click.
    original = replace(root, binding=replace(source, target=29))
    data['ready'] = True
    worker.pending = (original, before, 0.)
    worker.target_sent = False
    worker.direct_target = None
    worker.direct_released = 0.
    guard = SimpleNamespace(tail_current=lambda: True, check_action=lambda snap, _: snap)
    current = {**target_snapshot(before, worker.pending, visual), 'visual': visual}
    assert worker.needs_ui(data)
    flags = (False, False, False)
    for update in ({'client_submission_position': 301}, {'local_player_id': 7}, {'options_pending': True}):
        stale = {**current, 'client': {**current['client'], **update}}
        assert not worker.retry_direct_target(stale, guard, worker.pending, flags)
    assert not worker.retry_direct_target({**current, 'options': []}, guard, worker.pending, flags)
    assert not worker.retry_direct_target({**current, 'visual': idle}, guard, worker.pending, flags)
    assert worker.retry_direct_target(current, guard, worker.pending, flags)
    assert sent[-1] == ('click', [.54, .30]) and len(sent) == 2
    assert not worker.retry_direct_target(current, guard, worker.pending, flags)
    assert worker.pending[0] == original


def test_activation_rechecks_unchanged_log_tails_only(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    monkeypatch.syspath_prepend(str(root / 'tools/live_replay'))
    from legacy_client.live import logs

    session = tmp_path / 'Logs/Hearthstone_2026_12_15_12_12_14'
    session.mkdir(parents=True)
    reader = logs.LogReader(tmp_path)
    reader.session = session
    reader.start_latest = reader.caught_up = reader.history_complete = True
    reader.connection = 'connected'
    reader.last_complete_poll_at = 10.
    for name in ('Power.log', 'GameNetLogger.log', 'LoadingScreen.log'):
        path = session / name
        path.write_bytes(b'line\n')
        reader.tails[name] = logs.Tail(path)
        assert reader.tails[name].poll()[2]
    from types import SimpleNamespace
    monkeypatch.setattr(logs, 'time', SimpleNamespace(monotonic=lambda:10.4))
    assert not reader.live_tail_current()
    assert reader.activation_tail_current()
    assert reader.last_complete_poll_at == 10. and not reader.live_tail_current()
    reader.last_complete_poll_at = 10.39
    for tail in reader.tails.values():
        tail.pending = b'partial'
        assert not reader.activation_tail_current()
        tail.pending = b''
        with tail.path.open('ab') as stream:
            stream.write(b'new\n')
        assert not reader.activation_tail_current()
        assert tail.offset == 5
        assert tail.poll()[2]
    reader.last_complete_poll_at = 10.
    power = reader.tails['Power.log']
    original = power.identity
    power.identity = (-1, -1)
    assert not reader.activation_tail_current()
    power.identity = original
    power.mtime_ns -= 1
    assert not reader.activation_tail_current()
    power.mtime_ns += 1
    reader.caught_up = False
    assert not reader.activation_tail_current()
    reader.caught_up = True
    reader.connection = 'restoring'
    assert not reader.activation_tail_current()
    reader.connection = 'connected'
    assert reader.activation_tail_current()
    clock = iter([10.4, 10.8])
    monkeypatch.setattr(logs.time, 'monotonic', lambda:next(clock))
    assert not reader.activation_tail_current()
    monkeypatch.setattr(logs.time, 'monotonic', lambda:10.8)
    (session.parent / 'Hearthstone_2026_12_15_15_12_14').mkdir()
    assert not reader.activation_tail_current()


def test_activation_cannot_place_minion_without_live_arrow(monkeypatch,tmp_path):
    pytest.importorskip('cv2')
    from types import SimpleNamespace
    from PIL import Image,ImageDraw
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools/live_replay'))
    from legacy_client.live.contracts import Binding,Blocked,Decision
    from legacy_client.live.controller import Controller
    from legacy_client.live.frame_gate import FrameGate
    from legacy_client.live.interactions import target_snapshot
    from legacy_client.live.practical import PracticalGeometry
    from legacy_client.live.actions import bind_actions

    board=[dict(entity_id=i,card_id='BG37_Giant_306' if i==6 else 'BG26_174',position=i)
           for i in range(1,8)]
    data=dict(game_id='g',phase='recruit',turn=9,local_player_id=3,gold=10,hand=[],
              choices=[],board=board,shop=[],log_position=300,client_submission_position=295,ready=True)
    options=[dict(id=8,entity=6,error='NONE',targets=(3,4)),dict(id=9,entity=6,error='NONE',targets=())]
    view=dict(pending=0,board=[dict(card_id=c['card_id']) for c in board],hand=[],shop=[])
    before=dict(game_id='g',revision=1,client=data,view=view,options=options,approximation={},
                action_profile='37.2-hsrl',visual={})
    b=Binding(28,'activate',source=6,option_id=8,targets=(3,4),target=3)
    root=Decision('g',1,'activate',28,b,'model','ckpt')
    pending=root,before,0.
    img=Image.new('RGB',(1000,625))
    w=SimpleNamespace(dpi=96,rect=(0,0,1000,625),token=lambda:'window')
    gate=FrameGate(SimpleNamespace(capture=lambda:(img,w),window=lambda:w),
                   dict(dpi=96,client_size=[1000,625],layouts=[]),clock=lambda:5.)
    geo=gate.geometry=PracticalGeometry.__new__(PracticalGeometry)
    monkeypatch.setattr(geo,'locations',lambda _:({'entity:6':(.65,.55),'entity:3':(.41,.55)},{}))
    assert gate.direct_admit(before,None,b)['activation_source_only']
    assert geo.plan(root,before)==[('click',[.65,.55]),('move_pointer',[.30,.42])]
    worker=Controller(SimpleNamespace(action_profile='37.2-hsrl',direct_dispatch=True),geo,None,
                      tmp_path,clock=lambda:5.,practical=True)
    worker.pending=pending
    worker.direct_released=0.
    guard=SimpleNamespace(tail_current=lambda:False,activation_tail_current=lambda:True,
                          check_action=lambda snap,_:snap)
    sent=[]
    monkeypatch.setattr(worker,'_execute',lambda plan,*a,**kw:sent.append(plan[0]))
    def attempt(s):
        return worker.retry_direct_target(s,guard,pending,(False,False,False))
    assert worker.needs_ui(data)
    idle,_=gate.direct_candidate(before,pending)
    assert not idle['target_open'] and not attempt({**before,'visual':idle})
    draw=ImageDraw.Draw(img)
    for x,y in ((610,334),(565,324),(520,314),(475,304),(430,294)):
        draw.rectangle((x-16,y-12,x+16,y+12),fill=(255,13,12))
    arrow,_=gate.direct_candidate(before,pending)
    assert arrow['target_open']
    stage={**target_snapshot(before,pending,arrow),'visual':arrow}
    hit=bind_actions(stage)[0]
    from legacy_client.live.pipeline import LivePipeline
    admitted=gate.direct_admit(stage,pending,hit)
    assert admitted['activation_target_hit']==(.41,.55)
    pipeline=SimpleNamespace(gate=gate,activation_tail_current=lambda:False)
    with pytest.raises(Blocked,match='before target press'):
        LivePipeline.pre_press(pipeline,dict(visual=admitted))
    pipeline.activation_tail_current=lambda:True
    LivePipeline.pre_press(pipeline,dict(visual=admitted))
    # Simulate a delay between admission and the actual target press.
    stale={**admitted,'activation_arrow_at':4.}
    def capture(*,park_pointer):
        assert not park_pointer
        return img,w
    with monkeypatch.context() as mp:
        mp.setattr(gate.backend,'capture',capture)
        LivePipeline.pre_press(pipeline,dict(visual=stale))
        with pytest.raises(Blocked,match='window changed'):
            LivePipeline.pre_press(pipeline,dict(visual={**stale,'window_token':'other'}))
        replies=iter([True,False])
        mp.setattr(pipeline,'activation_tail_current',lambda:next(replies))
        with pytest.raises(Blocked,match='log changed during'):
            LivePipeline.pre_press(pipeline,dict(visual=stale))
        mp.setattr(pipeline,'activation_tail_current',lambda:True)
        ticks=iter([5.,5.,5.6])
        mp.setattr(gate,'clock',lambda:next(ticks))
        with pytest.raises(Blocked,match='recheck expired'):
            LivePipeline.pre_press(pipeline,dict(visual=stale))
        mp.setattr(gate,'clock',lambda:5.)
        mp.setattr(gate.backend,'capture',lambda **kw:(Image.new('RGB',img.size),w))
        with pytest.raises(Blocked,match='arrow missing'):
            LivePipeline.pre_press(pipeline,dict(visual=stale))
    for bad in (idle,{**arrow,'observed_at':0}):
        with pytest.raises(Blocked,match='fresh activation arrow'):
            gate.direct_admit({**stage,'visual':bad},pending,hit)
    with pytest.raises(Blocked,match='authorization changed'):
        target_snapshot({**before,'options':options[1:]},pending,arrow)
    for change in (dict(board=board[::-1]),dict(client_submission_position=301),
                   dict(interaction={**stage['client']['interaction'],'option_id':9})):
        assert not attempt({**stage,'client':{**stage['client'],**change}})
    assert not sent and attempt(stage)
    assert sent==[('click',[.41,.55])]
    assert not attempt(stage)
    worker.direct_target=(*worker.direct_target[:2],0.)
    assert not attempt({**stage,'visual':idle})
    assert not attempt({**stage,'options':options[1:]})
    assert len(sent)==1


def test_first_unsent_gesture_after_manual_reconnect(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.controller import Controller
    before = dict(game_id='generation-2', turn=11, local_player_id=2, gold=13, log_position=218566,
                  network_match='same-match', reconnected_setup=123., client_submission_position=None)
    idle = dict(before, ready=True, log_position=218582)
    assert Controller.direct_no_submission(idle, before, 12455)
    for change in ({'client_submission_position':218591}, {'network_match':'other'},
                   {'reconnected_setup':124.}, {'game_id':'generation-3'}, {'options_pending':True}):
        assert not Controller.direct_no_submission(dict(idle, **change), before, 12455)
    assert not Controller.direct_no_submission({k:v for k,v in idle.items() if k!='client_submission_position'}, before, 12455)


def test_inges_native_power_count_survives_form_changes(monkeypatch):
    from types import SimpleNamespace
    project = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(project / 'desktop'))
    monkeypatch.syspath_prepend(str(project / 'tools/live_replay'))
    from legacy_client.live.policy import primary_hymn_uses
    from legacy_protocol.power import Entity

    def entity(eid, cid, owner, kind='HERO_POWER'):
        return Entity(eid, cid, tags={'CONTROLLER': str(owner), 'CARDTYPE': kind})

    entities = {1: entity(1, 'BG26_HERO_102p', 7), 2: entity(2, 'BG26_HERO_102p2', 7),
                3: entity(3, 'other_power', 7), 4: entity(4, 'BG26_HERO_102p', 5),
                5: entity(5, 'minion_activation', 7, 'MINION')}
    reader = SimpleNamespace(history_complete=True, state=SimpleNamespace(entities=entities),
                             power_uses={1: 2, 2: 1, 3: 1, 4: 2, 5: 3})
    view = {'hero': 'BG26_HERO_102', 'power0': 'BG26_HERO_102p2', 'power1': 'other_power'}
    tags = {'NUM_TIMES_HERO_POWER_USED_THIS_GAME': '4'}
    assert primary_hymn_uses(reader, view, 7, tags) == 3
    assert primary_hymn_uses(reader, view, 7, {'NUM_TIMES_HERO_POWER_USED_THIS_GAME': '5'}) is None
    assert primary_hymn_uses(reader, dict(view, power0='other_power'), 7, tags) is None
    reader.history_complete = False
    assert primary_hymn_uses(reader, view, 7, tags) is None


def test_normal_purchase_checks_the_shop_source_instead_of_hand_animation(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import Binding
    from legacy_client.live.frame_gate import dependency_regions

    geometry=SimpleNamespace(plan=lambda *_:[('drag',(.5,.35),(.5,.95))])
    binding=Binding(11,'buy',source=11)
    snapshot={'game_id':'test','revision':1,'view':{'pending':0},'client':{
        'shop':[{'entity_id':11}],'hand':[{'entity_id':12}],
    }}
    monkeypatch.setattr('legacy_client.live.contracts.state_stamp',lambda _:'test-stamp')
    normal=dependency_regions({},snapshot,binding,action_local=True,geometry=geometry)
    full=dependency_regions({},snapshot,binding,geometry=geometry)
    assert normal==[full[0],full[2]]
    snapshot['client']['shop']=[]
    assert dependency_regions({},snapshot,binding,action_local=True,geometry=geometry)==full


def test_default_release_model_requires_its_own_confirmed_engine_and_manifest(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from release_deployment import OfficialDeployment

    release = {'engine': 'fixed-engine', 'source_commit': 'release-source', 'wheel_sha256': 'fixed-wheel', 'roster': {'B24': {'sha256': 'fixed-model'}},
               'cohorts': {'confirmation': {'manifest_sha256': 'fixed-manifest'}}}
    deployment = OfficialDeployment(tmp_path, {'catalog_sha256': 'fixed-catalog', 'qualification_sha256': 'qualification'}, release)
    (tmp_path / 'B24.pt').touch()
    assert deployment.default_model() is None

    def publish(summary):
        payload = json.dumps(summary).encode('utf-8')
        (tmp_path / 'confirmation-summary.json').write_bytes(payload)
        pointer = {'model': 'B24', 'engine': 'fixed-engine', 'checkpoint_sha256': 'fixed-model',
                   'client_build': '37.2.0.258741', 'source_commit': 'release-source', 'qualification_sha256': 'qualification',
                   'catalog_sha256': 'fixed-catalog', 'confirmation_sha256': hashlib.sha256(payload).hexdigest()}
        (tmp_path / 'deployment.json').write_text(json.dumps(pointer), encoding='utf-8')

    confirmation = {'deployment': 'B24', 'cohort': 'confirmation', 'engine': 'fixed-engine',
                    'wheel_sha256': 'fixed-wheel', 'manifest_sha256': 'fixed-manifest'}
    publish(confirmation)
    assert deployment.default_model() == 'B24'
    publish({**confirmation, 'manifest_sha256': 'selection-manifest'})
    with pytest.raises(ValueError, match='默认模型'):
        deployment.default_model()


@pytest.mark.parametrize("flag,method", [("--opening-test","opening_test"), ("--queue-test","queue_test")])
def test_opening_entry_uses_active_champion_without_explicit_model(monkeypatch, flag, method):
    import sys
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "desktop"))
    monkeypatch.syspath_prepend(str(root / "tools/live_replay"))
    import hsrl_live

    deployment = SimpleNamespace(models=lambda: ("historical","champion"), default_model=lambda: "champion")
    monkeypatch.setattr(hsrl_live.OfficialDeployment, "open", lambda: deployment)
    monkeypatch.setattr(sys, "argv", ["hsrl_live.py", flag])
    calls = []
    def record(runner, directory, model):
        calls.append((runner.deployment, model))
        return {"status": "recorded"}
    monkeypatch.setattr(hsrl_live.Runner, method, record)
    hsrl_live.main()
    assert calls == [(deployment, "champion")]


def test_opening_test_requires_verified_build_and_current_owned_offer(monkeypatch, tmp_path):
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    monkeypatch.syspath_prepend(str(root / 'tools/live_replay'))
    import hsrl_live
    from live_session import CLIENT_BUILD

    def unexpected(_directory=None):
        pytest.fail('A game without an owned hero offer prepared input or loaded B24')

    runner = hsrl_live.Runner(None)
    monkeypatch.setattr(hsrl_live, 'installation_build', lambda _directory: '37.2.0.other')
    monkeypatch.setattr(hsrl_live, 'LiveLog', unexpected)
    monkeypatch.setattr(hsrl_live, 'ClientWindow', unexpected)
    monkeypatch.setattr(hsrl_live, 'B24', unexpected)
    assert runner.opening_test(tmp_path) == {'status': 'opening_installation_build_unverified'}

    monkeypatch.setattr(hsrl_live, 'installation_build', lambda _directory: CLIENT_BUILD)
    monkeypatch.setattr(hsrl_live, 'LiveLog', lambda _directory: SimpleNamespace(capture_binding=lambda: None, current=None))
    assert runner.opening_test(tmp_path) == {'status': 'opening_not_available'}


def test_window_activation_rechecks_foreground_and_process(monkeypatch):
    from itertools import chain, repeat
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    import client_window
    from client_window import ClientWindow

    monkeypatch.setattr(client_window, 'sleep', lambda _: None)
    window = object.__new__(ClientWindow)
    calls = []
    window.user = SimpleNamespace(SetForegroundWindow=calls.append, ShowWindow=lambda *_: None, BringWindowToTop=lambda _: None)
    first = {'window': 7, 'process_id': 12, 'foreground': False}
    for candidate, accepted in (({**first, 'foreground': True}, True),
                                ({**first, 'foreground': True, 'process_id': 21}, False), (first, False)):
        snapshots = chain((first,), repeat(candidate))
        window.current = lambda: next(snapshots)
        assert window.activate() == (candidate if accepted else None)
    assert calls == [7] * 5


def test_race_panel_locator_requires_unique_heading_and_nearby_tribes(monkeypatch):
    from types import SimpleNamespace
    from PIL import Image

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools/live_replay'))
    from lobby_screen import race_panel_region

    image = Image.new('RGB', (800, 480))
    labels = [('本局对战中的', 118, 240, 136, 23), ('随从类型：', 262, 240, 112, 23),
              ('野兽、恶魔、机械、海盗和畸变怪', 118, 286, 440, 25)]

    def ocr(rows):
        return lambda _image, **_options: SimpleNamespace(
            txts=[text for text, *_ in rows], scores=[.98] * len(rows),
            boxes=[((x, y), (x + w, y), (x + w, y + h), (x, y + h)) for _, x, y, w, h in rows])

    region = race_panel_region(image, ocr(labels))
    assert region.contains((118, 240)) and region.contains((557, 310))
    assert not region.contains((40, 340))
    with pytest.raises(ValueError, match='unique'):
        race_panel_region(image, ocr(labels[2:]))
    with pytest.raises(ValueError, match='not visible next to its heading'):
        race_panel_region(image, ocr((*labels[:2], ('野兽、恶魔、机械、海盗和畸变怪', 118, 435, 440, 25))))
    with pytest.raises(ValueError, match='unique'):
        race_panel_region(image, ocr((*labels, ('本局对战中的随从类型', 118, 20, 280, 25))))

    from hero_selection import races_from_panel

    inline = (('选择一个英雄', 300, 90, 200, 30), ('恶魔，畸变怪，野兽，鱼人，龙', 250, 140, 320, 25))
    region = race_panel_region(image, ocr(inline))
    assert region.contains((301, 93)) and region.contains((569, 163))
    assert races_from_panel([('选择一个英雄', .99, (.5, .2)), (inline[1][0], .95, (.5, .32))]) == (
        'DEMON', 'ABERRATION', 'BEAST', 'MURLOC', 'DRAGON')


def test_hero_portrait_geometry_requires_current_offer_and_unique_selection(monkeypatch, tmp_path):
    from dataclasses import replace

    pytest.importorskip('scipy')
    from PIL import Image, ImageDraw

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    monkeypatch.syspath_prepend(str(root / 'tools/live_replay'))
    from geometry import Rectangle
    from hero_screen import HeroPortraits
    from legacy_protocol.model import Card, InteractionContext, Observation, Phase
    from live_capture import CaptureBinding, CaptureJournal, ClientCapture

    choices = (Card(13, 'HERO_A', card_type='HERO', position=1), Card(21, 'HERO_B', card_type='HERO', position=2))
    context = InteractionContext('choice', 1, 1, 1, owner=1, choice_type='MULLIGAN', protocol='server_single')
    current = Observation(mode='GT_BATTLEGROUNDS', phase=Phase.CHOICE, local_player_id=1, build='258741',
                          game_id='power-1', revision=13, log_position=40, choices=choices, interaction=context)
    binding = CaptureBinding('log', 'match', 'power-1', '258741', 13, 0, 40, 'choice', None, 1, (13, 21), 0)
    image = Image.new('RGB', (800, 480), '#362413')
    for center in (322, 478):
        ImageDraw.Draw(image).rectangle((center - 56, 102, center + 56, 214), outline='#843bd0', width=8)
    screen = ClientCapture(image, binding, {'window': 7, 'process_id': 71, 'dpi': 144, 'origin': (0, 0)}, 6., 6.02)
    portraits = HeroPortraits.read(screen, current)
    panel = Rectangle(130, 220, 540, 140)
    frame = portraits.selection_frame(screen, current, panel)
    assert [frame.regions[f'entity:{card.entity_id}'].center[0] for card in choices] == [322, 478]
    assert frame.regions['panel:available_races'] == panel

    blue_only = image.copy()
    ImageDraw.Draw(blue_only).rectangle((346, 368, 455, 394), fill='#30adff')
    with pytest.raises(ValueError, match='unique selected portrait'):
        portraits.confirmation_frame(replace(screen, image=blue_only), current)
    lit = blue_only.copy()
    ImageDraw.Draw(lit).rectangle((419, 100, 537, 216), outline='#18f020', width=5)
    found = portraits.confirmation_frame(replace(screen, image=lit), current)
    assert found.selected == (21,) and found.regions['control:confirm'].center == (401, 381)
    with pytest.raises(ValueError, match='existing selection'):
        portraits.selection_frame(replace(screen, image=lit), current, panel)
    shifted = replace(screen, image=lit, viewport={**screen.viewport, 'dpi': 192})
    with pytest.raises(ValueError, match='same hero offer'):
        portraits.confirmation_frame(shifted, current)
    changed_cards = replace(current, choices=(choices[0], replace(choices[1], card_id='NEW_HERO')))
    with pytest.raises(ValueError, match='same hero offer'):
        portraits.confirmation_frame(replace(screen, image=lit), changed_cards)
    with pytest.raises(ValueError, match='complete owned hero offer'):
        portraits.selection_frame(screen, replace(current, client_task_list=8), panel)

    both = lit.copy()
    ImageDraw.Draw(both).rectangle((263, 100, 381, 216), outline='#18f020', width=5)
    with pytest.raises(ValueError, match='unique selected portrait'):
        portraits.confirmation_frame(replace(screen, image=both), current)

    journal = CaptureJournal(tmp_path / 'opening')
    assert 'hero_portrait_candidates' not in journal.save(replace(screen, image=Image.new('RGB', image.size)))
    assert journal.due(binding, choice_offer=True)
    assert journal.save(screen) is None
    assert len(journal.save(screen, hero_portraits=portraits.boxes)['hero_portrait_candidates']) == 2
    assert not journal.due(binding, choice_offer=True)


def test_control_worker_requires_own_terminal_before_advancing_and_stops_before_input(monkeypatch):
    from queue import SimpleQueue
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    from hsrl_live import Runner

    def game(match, done=False):
        return SimpleNamespace(match=match, turn=3, phase='game_over' if done else 'recruit', outcome='lost' if done else None)

    events = iter((game('old', True), game('first'), game('foreign'), game('first', True),
                   game('first', True), game('second'), game('second', True), game('stop')))

    class Log:
        def poll(self):
            self.binding = next(events)
            return {'terminal_log_confirmed': self.binding.phase == 'game_over'}

        def capture_binding(self, *, refresh):
            assert not refresh
            return self.binding

    class Control:
        def __init__(self):
            self.log = Log()
            self.controller = SimpleNamespace(paused=False, pending=None)
            self.frames = []

        def pause(self):
            self.controller.paused = True

        def step(self, frame, *, foreground):
            self.frames.append(frame.match_token)
            return SimpleNamespace(state='dispatched', detail='awaiting_client_receipt')

        def observe_pending(self):
            return SimpleNamespace(state='waiting', detail='no_pending')

    output = SimpleQueue()
    worker, control = Runner(output), Control()

    def qualified(binding):
        if binding.match == 'stop':
            worker.stop.set()
        return SimpleNamespace(match_token=binding.match), dict(foreground=7)

    assert worker.drive_control(control, qualified, continuous=True) == '已停止'
    assert control.frames == ['first', 'second'] and control.controller.paused
    terminal = []
    while not output.empty():
        if 'match' in (event := output.get_nowait()):
            terminal.append(event['match'])
    assert terminal == [1, 2]


def test_live_log_uses_newest_session_and_only_complete_lines(monkeypatch, tmp_path):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))
    import live_session

    monkeypatch.setattr(live_session, "DEPLOYMENT", tmp_path)
    monkeypatch.setattr(live_session, "RELEASE", tmp_path)
    receipt = tmp_path / "windows-preflight.json"
    layout = {"N_BOARD": 7, "N_HAND": 16, "N_SHOP": 8, "N_CHOICE": 16, "N_POS": 8,
              "A_END": 0, "A_REFRESH": 1, "A_FREEZE": 2, "A_UPGRADE": 3, "A_HERO_POWER": 4,
              "A_BUY": 8, "A_SELL": 16, "A_ACTIVATE": 23, "A_CHOOSE": 30, "A_PLAY": 46, "A_MAGNETIZE": 174}
    receipt.write_text(json.dumps({"layout": layout, "ordered_card_ids_sha256": hashlib.sha256(b"A").hexdigest()}),
                       encoding="utf-8")
    payload = json.dumps(dict(meta={"build": live_session.CLIENT_BUILD}, cards=[{"id": "A"}], aliases={})).encode()
    catalog = tmp_path / "replay-catalog.json"
    catalog.write_bytes(payload)
    monkeypatch.setattr(live_session, "CLIENT_CATALOG_SHA256", hashlib.sha256(payload).hexdigest())
    old = tmp_path / "Logs" / "Hearthstone_2026_12_01_23_00_00"
    old.mkdir(parents=True)
    (old / "Power.log").write_bytes(b"D 00:00:00.001 GameState.DebugPrintGame() - BuildNumber=255790\n")
    active = tmp_path / "Logs" / "Hearthstone_2026_12_02_02_20_00"
    active.mkdir()
    observer = live_session.LiveLog(tmp_path)

    assert observer.poll()["lines"] == 0
    current = active / "Power.log"
    current.write_bytes((old / "Power.log").read_bytes())
    observer.READ_BYTES = 16
    first = observer.poll()
    assert first["lines"] == 0 and "追读" in first["status"]
    observer.READ_BYTES = 2 * 1024 * 1024
    stale = observer.poll()
    assert stale["build"] == "255790" and "不一致" in stale["status"] and "phase" not in stale
    current.write_bytes(b"")
    assert observer.poll().get("build") is None
    current.write_bytes(b"D 02:20:00.001 GameState.DebugPrintGame() - BuildNumber=258")
    assert observer.poll()["lines"] == 0
    with current.open("ab") as stream:
        stream.write(b"741\n")
    assert observer.poll()["build"] == "258741"

    current.write_bytes(b"")
    assert observer.poll()["lines"] == 0
    assert observer.poll().get("build") is None

    net = active / "GameNetLogger.log"

    def announce(second, reconnect=False):
        return (
            f"I 02:20:{second:02d}.1 Network.GotoGameServe() - "
            f"address= 127.0.0.1:1119, game=33, client=9, spectateKey=0 reconnecting={reconnect}\n"
            f"I 02:20:{second:02d}.2 Network.OnGameServerConnectEvent() - Connected to game server with error code ERROR_OK\n"
            f"I 02:20:{second:02d}.3 GameMgr.OnGameSetup()\n"
        )

    def new_game(second, build=True):
        power = f"D 02:20:{second:02d}.0 GameState.DebugPrintPower() - "
        header = f"D 02:20:{second:02d}.0 GameState.DebugPrintGame() - "
        rows = [power + "CREATE_GAME", header + "GameType=GT_BATTLEGROUNDS"]
        if build:
            rows += [header + "BuildNumber=258741"]
        rows += [power + body for body in (
            "Player EntityID=2 PlayerID=1", "tag=TURN value=4", "tag=RESOURCES value=7", "tag=PLAYER_TECH_LEVEL value=3",
            "FULL_ENTITY - Creating ID=9 CardID=TB_BaconShop_8p_Reroll_Button", "tag=CONTROLLER value=1",
            "tag=CARDTYPE value=GAME_MODE_BUTTON", "tag=ZONE value=PLAY",
            "FULL_ENTITY - Creating ID=100 CardID=A", "tag=PLAYER_ID value=2", "tag=CARDTYPE value=HERO",
            "tag=ZONE value=SETASIDE", "tag=PLAYER_LEADERBOARD_PLACE value=1", "tag=PLAYER_TECH_LEVEL value=4")]
        options = f"D 02:20:{second:02d}.1 GameState.DebugPrintOptions() - "
        rows += [options + "id=6", options + "option 0 type=POWER mainEntity=9 error=NONE",
                 f"I 02:20:{second:02d}.2 TestFixture.EndOptionPacket()"]
        return "\n".join(rows) + "\n"

    net.write_text(announce(1), encoding="utf-8")
    current.write_text(new_game(2), encoding="utf-8")
    live = observer.poll()
    assert live["network"] == "connected" and live["phase"] == "recruit" and live["match_logs_aligned"]
    assert observer.current is not None and observer.current.actions
    binding = observer.capture_binding(refresh=False)
    assert (binding.phase, binding.turn, binding.cursor) == ("recruit", 4, observer.current.log_position)
    assert binding.match == live["match_token"] and observer.capture_binding() == binding
    receipt_scope = observer.receipt_observation()
    assert receipt_scope[:2] == (binding.stream, binding.match)
    assert receipt_scope[2].log_position == binding.cursor
    from geometry import FrameProof, Rectangle
    from recruit_inputs import RecruitFacts

    observed = observer.current
    races = tuple(sorted(("BEAST", "DEMON", "DRAGON", "MECHANICAL", "PIRATE")))
    opening = live_session.LobbyEvidence(observer.lobby_scope(observed), observed.log_position, races, None,
                                        observer.network.setup_at)
    observer.lobby_evidence = opening
    offered = FrameProof(7, "258741", observer.stream, observed.game_id, observed.revision, 0, 5.,
                         (350, 350), {"portrait:100": Rectangle(20, 50, 42, 46),
                                      "control:recruit_timer": Rectangle(310, 170, 24, 20)}, origin=(20, 30),
                         match_token=live["match_token"], log_position=observed.log_position)
    assert observer.authorizes(offered)
    assert [row.text for row in observer.opponent_labels(offered, foreground=7, monotonic_now=5.)] == ["4本"]
    assert not observer.opponent_labels(replace(offered, match_token=None), foreground=7, monotonic_now=5.)
    assert live["shop_with_quote"] == 0 and not live["unknown_own_card_fields"]
    with pytest.raises(ValueError, match="Unverified recruit inputs"):
        observer.recruit_decision_inputs(offered, RecruitFacts(offered, {}, {}, {}, None),
                                         foreground=7, monotonic_now=5.)

    with current.open("a", encoding="utf-8") as stream:
        stream.write("D 02:20:03.0 PowerProcessor.PrepareHistoryForCurrentTaskList() - m_currentTaskList=8\n")
    playing = observer.capture_binding()
    assert playing and {proof["reason"] for proof in observer.capture_layout(playing).values()} == {"client_task_list_active"}
    with current.open("a", encoding="utf-8") as stream:
        stream.write("D 02:20:03.1 PowerProcessor.EndCurrentTaskList() - m_currentTaskList=8\n")
    settled = observer.capture_binding()
    assert settled and all(proof["reason"] != "client_task_list_active" for proof in observer.capture_layout(settled).values())

    power = "D 02:20:04.0 GameState.DebugPrintPower() - "
    menu = "D 02:20:04.1 GameState.DebugPrintEntityChoices() - "
    with current.open("a", encoding="utf-8") as stream:
        lines = (
            power + "FULL_ENTITY - Creating ID=41 CardID=TB_BaconShop_Triples_01",
            power + "FULL_ENTITY - Creating ID=42 CardID=A",
            power + "tag=CARDTYPE value=MINION",
            power + "FULL_ENTITY - Creating ID=43 CardID=A",
            power + "tag=CARDTYPE value=MINION",
            menu + "id=12 PlayerId=1 ChoiceType=GENERAL CountMin=1 CountMax=1",
            "I 02:20:04.2 TestFixture.FlushAfterDiscoverHeader()",
        )
        stream.write("\n".join(lines) + "\n")
    assert "phase" not in observer.poll()
    assert observer.capture_binding(refresh=False) is None and not observer.authorizes(offered)
    with current.open("a", encoding="utf-8") as stream:
        stream.write(menu + "Source=41\n" + menu + "Entities[1]=43\n")
    assert "phase" not in observer.poll()
    with current.open("a", encoding="utf-8") as stream:
        stream.write("I 02:20:04.2 TestFixture.EndDiscoverPacket()\n")
    assert "phase" not in observer.poll()
    with current.open("a", encoding="utf-8") as stream:
        stream.write(menu + "Entities[0]=42\n" + "I 02:20:04.3 TestFixture.EndDiscoverPacket()\n")
    assert observer.poll()["phase"] == "choice" and observer.state.options_pending
    assert observer.current.interaction.source_entity == 41 and not observer.current.options_pending
    assert [card.entity_id for card in observer.current.choices] == [42, 43]
    choice_binding = observer.capture_binding(refresh=False)
    assert (choice_binding.request, choice_binding.choices) == (12, (42, 43))
    assert choice_binding.sample_key != binding.sample_key
    with current.open("a", encoding="utf-8") as stream:
        chosen = "D 02:20:05.0 GameState.DebugPrintEntitiesChosen() - "
        stream.write(chosen + "id=12 PlayerId=1 EntitiesCount=1\n" + chosen + "Entities[0]=42\n")
    assert "phase" not in observer.poll() and observer.state.options_pending
    with current.open("a", encoding="utf-8") as stream:
        option = "D 02:20:05.1 GameState.DebugPrintOptions() - "
        stream.write(option + "id=7\n" + option + "option 0 type=POWER mainEntity=9 error=NONE\n"
                     + "I 02:20:05.2 TestFixture.EndRecruitPacket()\n")
    assert observer.poll()["phase"] == "recruit" and not observer.state.options_pending

    with net.open("a", encoding="utf-8") as stream:
        stream.write("I 02:20:10.0 Network.OnGameServerDisconnectEvent() - Disconnected")
    assert not observer.authorizes(offered)
    incomplete = observer.poll()
    assert "phase" not in incomplete and not incomplete["match_logs_aligned"]
    with net.open("a", encoding="utf-8") as stream:
        stream.write("\n")
    gone = observer.poll()
    assert gone["network"] == "disconnected" and "phase" not in gone
    assert observer.capture_binding(refresh=False) is None and observer.receipt_observation() is None

    with net.open("a", encoding="utf-8") as stream:
        stream.write(announce(11, reconnect=True))
    restored = observer.poll()
    assert restored["network"] == "connected" and "phase" not in restored and not restored["match_logs_aligned"]
    assert observer.network.reconnected and not restored.get("opening_evidence_reconnected")
    assert not observer.opponent_labels(offered, foreground=7, monotonic_now=5.)
    with current.open("a", encoding="utf-8") as stream:
        stream.write(new_game(12, build=False))
    assert observer.poll()["build"] is None
    assert observer.reconnect_lobby is opening and observer.lobby_evidence is None
    with current.open("a", encoding="utf-8") as stream:
        stream.write("D 02:20:12.2 GameState.DebugPrintGame() - BuildNumber=258741\n")
    current_generation = observer.poll()
    assert current_generation["match_logs_aligned"] and current_generation["phase"] == "recruit"
    assert current_generation["opening_evidence_reconnected"] and observer.reconnect_lobby is None
    assert observer.lobby_evidence.scope == observer.lobby_scope(observer.current)
    assert observer.lobby_evidence.setup_at > opening.setup_at and observer.lobby_evidence.cursor == opening.cursor
    assert observer.merge_lobby_fields(observer.current, {}, {}) == (
        {"lobby_races": races, "deity": None}, {"has_deity": 0, "deity_attack": 0, "deity_health": 0})
    assert not observer.authorizes(offered)

    def playstate(second, entity, value):
        return (f"D 02:20:{second:02d}.4 GameState.DebugPrintPower() - "
                f"TAG_CHANGE Entity={entity} tag=PLAYSTATE value={value}\n")

    with current.open("a", encoding="utf-8") as stream:
        stream.write(playstate(13, 100, "LOSING"))
    assert not observer.poll().get("terminal_log_confirmed")
    assert observer.outcome is None
    with current.open("a", encoding="utf-8") as stream:
        stream.write(playstate(14, 2, "LOSING"))
    assert not observer.poll().get("terminal_log_confirmed")
    assert observer.outcome == "eliminated" and observer.current is None
    settling = observer.capture_binding(refresh=False)
    assert (settling.phase, settling.outcome) == ("settlement", "eliminated")
    with net.open("a", encoding="utf-8") as stream:
        stream.write("I 02:20:15.0 Network.DisconnectFromGameServer() - Reason: EndGameScreen\n")
        stream.write("I 02:20:15.1 Network.OnGameServerDisconnectEvent() - Disconnected\n")
    ended = observer.poll()
    assert ended["terminal_log_confirmed"] and ended["phase"] == "game_over" and ended["outcome"] == "eliminated"
    assert not observer.network.reconnected
    assert observer.current is None
    ended_binding = observer.capture_binding(refresh=False)
    assert ended_binding.phase == "game_over" and ended_binding.match == binding.match
    assert ended_binding.sample_key != settling.sample_key
    with net.open("a", encoding="utf-8") as stream:
        stream.write(announce(16, reconnect=True).replace("game=33,", "game=34,"))
    assert not observer.poll().get("terminal_log_confirmed")
    assert not observer.network.reconnected
    with current.open("a", encoding="utf-8") as stream:
        stream.write(new_game(17))
    assert not observer.poll().get("opening_evidence_reconnected") and observer.lobby_evidence is None
    with current.open("a", encoding="utf-8") as stream:
        stream.write(playstate(18, 2, "CONCEDED"))
        stream.write(playstate(19, 2, "LOST"))
    with net.open("a", encoding="utf-8") as stream:
        stream.write("I 02:20:20.0 Network.OnGameServerDisconnectEvent() - Disconnected\n")
        stream.write("I 02:20:21.0 Network.DisconnectFromGameServer() - Reason: EndGameScreen\n")
    assert not observer.poll().get("terminal_log_confirmed")
    assert observer.outcome == "conceded"

    # The same file ID and byte length can survive a truncate-and-regrow between polls.
    prior = current.read_bytes()
    new = prior.replace(b"BuildNumber=258741", b"BuildNumber=255790")
    assert len(new) == len(prior)
    stamp = current.stat()
    current.write_bytes(new)
    os.utime(current, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    rewritten = observer.poll()
    assert rewritten["build"] == "255790" and "phase" not in rewritten

    catalog.write_bytes(payload + b" ")
    with pytest.raises(ValueError, match="指纹"):
        live_session.LiveLog(tmp_path)


def test_public_rating_requires_unique_visible_name_and_fresh_matching_season(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from ratings import Rank, Snapshot

    score = Rank("测试甲", 10425, 1)
    snapshot = Snapshot(19, (score, Rank("测试乙", 9010, 2), Rank("测试乙", 8890, 3)), 1000.)
    lobby = {1: "测试甲#10001", 2: "测试乙#10002", 3: "未上榜"}
    assert snapshot.match(lobby, season_id=19, now=3200.) == {1: score, 2: None, 3: None}
    assert snapshot.match(lobby, season_id=19, now=4700.) == dict.fromkeys(lobby)
    assert snapshot.match(lobby, season_id=20, now=3200.) == dict.fromkeys(lobby)
    overlap = {**lobby, 4: "测试甲#10003"}
    assert snapshot.match(overlap, season_id=19, now=3200.) == dict.fromkeys(overlap)


def test_public_tavern_level_uses_leaderboard_hero_not_combat_clone(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from legacy_protocol.model import Observation, Phase
    from legacy_protocol.power import Entity, PowerState
    from public_opponents import Opponent, visible_opponents

    tags = {"CARDTYPE": "HERO", "ZONE": "SETASIDE", "PLAYER_ID": "2", "PLAYER_LEADERBOARD_PLACE": "1"}
    source = PowerState()
    source.entities[100] = Entity(100, "HERO", tags={**tags, "PLAYER_TECH_LEVEL": "4"})
    source.entities[101] = Entity(101, "HERO", tags={**tags, "ZONE": "PLAY", "BACON_COMBAT_PHASE_HERO": "1",
                                                      "PLAYER_TECH_LEVEL": "6"})
    frame = Observation(mode="GT_BATTLEGROUNDS", phase=Phase.COMBAT, local_player_id=1)
    assert visible_opponents(source, frame) == (Opponent(2, 100, 4, 1),)
    source.entities[102] = Entity(102, "OTHER_HERO", tags=tags)
    assert visible_opponents(source, frame) == ()


def test_opponent_badges_follow_hero_after_leaderboard_moves(monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from geometry import FrameProof, Rectangle
    from legacy_protocol.model import Observation, Phase
    from legacy_protocol.power import Entity, PowerState
    from opponent_overlay import opponent_badges
    from ratings import Rank, Snapshot

    state = PowerState(1)
    state.build = "258741"
    state.mode = "GT_BATTLEGROUNDS"
    state.revision = 8
    state.power_lines = 100
    tags = {"CARDTYPE": "HERO", "ZONE": "SETASIDE"}
    state.entities = {
        100: Entity(100, "HERO_A", tags={**tags, "PLAYER_ID": "2", "PLAYER_LEADERBOARD_PLACE": "1",
                                         "PLAYER_TECH_LEVEL": "4"}),
        200: Entity(200, "HERO_B", tags={**tags, "PLAYER_ID": "3", "PLAYER_LEADERBOARD_PLACE": "2",
                                         "PLAYER_TECH_LEVEL": "5"}),
    }
    observation = Observation(game_id="power-0", build=state.build, mode=state.mode, phase=Phase.RECRUIT,
                              local_player_id=1, revision=8, log_position=100)
    upper, lower = Rectangle(20, 70, 42, 46), Rectangle(20, 140, 42, 46)
    frame = FrameProof(7, state.build, "live-log", observation.game_id, 8, 0, 5., (420, 400),
                       {"portrait:100": upper, "portrait:200": lower}, origin=(700, 100), log_position=100)
    ratings = Snapshot(19, (Rank("甲", 15300, 1), Rank("乙", 15000, 2)), 1000.)
    lobby = {1: "本机", 2: "甲#1234", 3: "乙"}

    def labels(proof, *, current=observation, foreground=7, now=5., names=lobby, season=19):
        return opponent_badges(state, current, proof, foreground=foreground, monotonic_now=now,
                               visible_names=names, ratings=ratings, season_id=season, rating_now=1300.)

    before = labels(frame)
    assert [(label.hero_entity, label.text) for label in before] == [(100, "4本 · 15300"), (200, "5本 · 15000")]
    moved = replace(frame, regions={"portrait:100": lower, "portrait:200": upper})
    after = labels(moved)
    assert [(label.hero_entity, label.text) for label in after] == [(100, "4本 · 15300"), (200, "5本 · 15000")]
    assert after[0].area == before[1].area and after[1].area == before[0].area
    assert [label.text for label in labels(frame, names={**lobby, 7: "甲#99999"})] == ["4本", "5本 · 15000"]
    assert [label.text for label in labels(frame, season=20)] == ["4本", "5本"]
    assert not labels(replace(frame, regions={"portrait:100": upper, "portrait:200": upper}))
    assert not labels(frame, foreground=99)
    assert not labels(frame, now=5.36)
    assert not labels(replace(frame, log_position=99))
    assert not labels(frame, current=replace(observation, phase=Phase.CHOICE))


def test_live_free_refresh_inventory_survives_button_replacement(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    monkeypatch.syspath_prepend(str(root / 'tools' / 'live_replay'))
    from legacy_client.live.projection import banked_refresh_count

    tag = 'BACON_FREE_REFRESH_COUNT'
    inventory = dict(card_id='Bacon_Free_Refresh_Player_Ench', controller=1, zone='PLAY', tags={tag:'2'})
    button = dict(card_id='TB_BaconShop_8p_Reroll_Button', controller=1, zone='PLAY', tags={tag:'2'})
    opponent = dict(inventory, controller=2, tags={tag:'9'})
    assert banked_refresh_count([inventory, button, opponent], {}, 1)[0] == 2
    assert banked_refresh_count([inventory, dict(button, zone='GRAVEYARD'), opponent], {}, 1)[0] == 2
    assert banked_refresh_count([dict(inventory, tags={tag:'1'}), button], {}, 1)[0] == 1
    assert banked_refresh_count([dict(inventory, tags={tag:'0'}), button], {}, 1)[0] == 0
    assert banked_refresh_count([button, opponent], {}, 1)[0] == 2
    assert banked_refresh_count([button, opponent], {tag:'1'}, 1) == (None, None)
    assert banked_refresh_count([dict(button, tags={'COST':'0'}), opponent], {}, 1) == (None, None)


def test_public_numeric_fields_leave_missing_counters_unset(monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from legacy_protocol.model import Action, Card, Kind, Observation, Phase
    from legacy_protocol.power import Entity, PowerState
    from public_fields import recruit_fields

    source = PowerState(1)
    source.revision = 8
    source.players[1] = 9
    source.entities[9] = Entity(9, tags={"PLAYSTATE": "PLAYING", "MAXRESOURCES": "99",
                                         "BACON_FREE_REFRESH_COUNT": "3", "BACON_WON_LAST_COMBAT": "0",
                                         "BACON_PLAYER_EXTRA_GOLD_NEXT_TURN": "5"})
    hero = Card(10, card_type="HERO", health=28, tags={"HEALTH": "30", "DAMAGE": "2", "ARMOR": "4"})
    refresh = Card(11, card_type="GAME_MODE_BUTTON", cost=2)
    frame = Observation(game_id="power-0", revision=8, mode="GT_BATTLEGROUNDS", phase=Phase.RECRUIT,
                        local_player_id=1, turn=4, gold=5, tavern_tier=3, hero=hero, controls=(refresh,),
                        actions=(Action(Kind.REFRESH, source=11),))
    fields, evidence, missing = recruit_fields(source, frame)
    assert fields["health"] == 28 and fields["armor"] == 4 and fields["refresh_cost"] == 2
    assert evidence["refresh_cost"] == "friendly_refresh_quote"
    assert (fields["free_refreshes"], fields["won_last"], fields["gold_next_turn"]) == (3, 0, 5)
    deity_fields = {"has_deity", "deity_attack", "deity_health"}
    assert {"max_gold_bonus", "chronum", "lost_last", *deity_fields}.issubset(missing)

    source.entities[9].tags.update(BACON_OLD_GOD_ATTACK="7", BACON_OLD_GOD_HEALTH="0")
    assert deity_fields.issubset(recruit_fields(source, frame)[2])
    source.entities[9].tags["BACON_OLD_GOD_HEALTH"] = "12"
    fields, evidence, missing = recruit_fields(source, frame)
    assert {key: fields[key] for key in deity_fields} == {"has_deity": 1, "deity_attack": 7, "deity_health": 12}
    assert evidence["deity_health"] == "own_player:BACON_OLD_GOD_HEALTH"
    assert not deity_fields.intersection(missing)

    player_tags = source.entities[9].tags
    player_tags.pop("BACON_FREE_REFRESH_COUNT")
    player_tags.update(BACON_BLOODGEMBUFFATKVALUE="2", BACON_BLOODGEMBUFFHEALTHVALUE="0")
    button = replace(refresh, card_id="TB_BaconShop_8p_Reroll_Button", controller=1, zone="PLAY",
                     tags={"BACON_FREE_REFRESH_COUNT": "7", "INTERACTABLE_OBJECT_COST": "0"})
    witnessed = replace(frame, controls=(button,))
    fields, evidence, missing = recruit_fields(source, witnessed)
    assert (fields["gem_attack"], fields["gem_health"], fields["free_refreshes"], fields["refresh_cost"]) == (2, 0, 7, 0)
    assert evidence["free_refreshes"] == "friendly_refresh_control:BACON_FREE_REFRESH_COUNT"
    assert evidence["gem_attack"] == "own_player:BACON_BLOODGEMBUFFATKVALUE"
    assert "free_refreshes" in recruit_fields(source, replace(witnessed, controls=(replace(button, controller=2),)))[2]
    player_tags["BACON_FREE_REFRESH_COUNT"] = "6"
    assert "free_refreshes" in recruit_fields(source, witnessed)[2]
    player_tags["BACON_BLOODGEMBUFFATKVALUE"] = "invalid"
    fields, _, missing = recruit_fields(source, witnessed)
    assert "gem_attack" in missing and fields["gem_health"] == 0

    source.game_entity = 2
    source.entities[2] = Entity(2, tags={"BACON_IN_COMBAT_PHASE": "1"})
    source.entities[9].tags["TURN"] = "3"
    source.feed('D 08:00:00.0000000 GameState.DebugPrintPower() - TAG_CHANGE Entity=9 '
                'tag=DAMAGE_DEALT_TO_HERO_LAST_TURN value=7')
    source.entities[2].tags["BACON_IN_COMBAT_PHASE"] = "0"
    witnessed = replace(witnessed, revision=source.revision)
    fields, evidence, missing = recruit_fields(source, witnessed)
    assert (fields['won_last'], fields['lost_last']) == (0, 1)
    assert evidence['lost_last'] == 'own_player:positive_damage_in_previous_combat'
    assert 'lost_last' in recruit_fields(source, replace(witnessed, turn=5))[2]
    source.entities[9].tags["BACON_WON_LAST_COMBAT"] = "1"
    assert {'won_last', 'lost_last'}.issubset(recruit_fields(source, witnessed)[2])


def test_solo_lobby_needs_the_solo_caption_and_a_unique_unblocked_start(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from lobby_screen import solo_start

    title = ("酒馆战棋", .93, (.373, .024))
    solo = ("八位参赛选手，只有一位可以胜出。", .99, (.356, .806))
    start = ("开始", 1., (.785, .79))
    assert solo_start((title, solo, start))["start"] == (.785, .79)
    assert solo_start((title, start)) is None
    assert solo_start((title, solo, start, ("重新连接", .99, (.5, .65)))) is None
    assert solo_start((title, solo, start, ("开始匹配", .99, (.8, .8)))) is None


def test_windows_driver_keeps_exact_physical_points_and_releases_after_focus_loss(monkeypatch):
    from contextlib import nullcontext
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/live_replay"))
    from geometry import FrameProof, Gesture, PixelSample, Rectangle
    from window_driver import WindowsGestureDriver

    class Fixture:
        mouse_down = False
        foreground = True
        layout = (160, 200)
        now = 5.
        point = None
        fail_after_down = False
        fail_before_down = False

        def __init__(self):
            self.events = []

        def current(self):
            return dict(physical_pixels=True, foreground=self.foreground, origin=self.layout,
                        window=7, width=350, height=350, process_id=17, dpi=144)

        def physical_coordinates(self):
            return nullcontext(True)

        def owns_point(self, window, point):
            return self.foreground and window == 7 and point[0] >= self.layout[0]

        def cursor(self):
            return self.point

        def pressed(self, _vk):
            return self.mouse_down

        def move(self, x, y):
            self.point = (x, y)
            self.events.append(self.point)

        def button(self, down):
            self.mouse_down = down
            self.events.append("down" if down else "up")

        def wait(self, duration):
            self.now += duration
            if self.fail_after_down and self.mouse_down:
                self.foreground = False
            if self.fail_before_down and not self.mouse_down:
                self.layout = (166, 200)

    frame = FrameProof(7, "258741", "log", "match", 5, 0, 5., (350, 350), {}, origin=(160, 200))
    drag = Gesture(frame, "drag", (10, 15), (40, 30))
    target = Fixture()
    native = WindowsGestureDriver(target, target, lambda proof: proof is frame,
                                  clock=lambda: target.now, wait=target.wait)
    assert not native.dispatch(replace(drag, frame=replace(frame, origin=(13, 200))))
    assert not native.viewport_matches(replace(frame, process_id=19))
    assert not native.viewport_matches(replace(frame, dpi=96))
    assert native.viewport_matches(replace(frame, process_id=17, dpi=144))
    assert target.events == []
    assert native.dispatch(drag)
    assert target.events[:2] == [(170, 215), "down"]
    assert target.events[-2:] == [(200, 230), "up"]
    assert target.now - frame.observed_at == pytest.approx(.06 + .07 + 12 * .008)

    target.events.clear()
    target.now = 5.28
    assert native.dispatch(Gesture(frame, "click", drag.start))
    assert target.events == [(170, 215), "down", "up"]
    assert target.now - frame.observed_at == pytest.approx(.28 + .07)

    target.events.clear()
    target.now = 5.
    target.fail_before_down = True
    assert not native.dispatch(drag)
    assert target.events == [(170, 215)]

    target.events.clear()
    target.now = 5.
    target.layout = frame.origin
    target.fail_before_down = False
    target.fail_after_down = True
    with pytest.raises(RuntimeError, match="unresolved"):
        native.dispatch(drag)
    assert target.events == [(170, 215), "down", "up"] and not target.mouse_down

    # The visible card fan can move on hover without changing the game log.
    image_type = pytest.importorskip("PIL.Image")
    image = image_type.new("RGB", (350, 350), (50, 70, 90))
    image.putpixel((10, 15), (255, 0, 20))
    image.putpixel((21, 14), (0, 255, 20))
    samples = tuple(PixelSample.from_image(image, region) for region in (
        Rectangle(6, 11, 8, 8), Rectangle(18, 11, 8, 8),
    ))
    guarded = replace(drag, press_samples=samples)
    moved = image.copy()
    moved.putpixel((21, 14), (0, 120, 20))
    live_image, log_authorized = image, True

    def read_pixels(*, bbox, all_screens):
        assert bbox == (166, 211, 186, 219) and all_screens
        assert target.events == [(170, 215)] and not target.mouse_down
        return live_image.crop((6, 11, 26, 19))

    target = Fixture()
    native = WindowsGestureDriver(target, target, lambda proof: proof is frame and log_authorized,
                                  clock=lambda: target.now, wait=target.wait, grab=read_pixels)
    live_image = moved
    assert not native.dispatch(guarded) and target.events == [(170, 215)]
    target.events.clear()
    target.now = 5.
    live_image = image

    def read_with_log_race(**options):
        nonlocal log_authorized
        result = read_pixels(**options)
        log_authorized = False
        return result

    native.grab = read_with_log_race
    assert not native.dispatch(guarded) and target.events == [(170, 215)]
    target.events.clear()
    target.now = 5.
    log_authorized = True
    native.grab = read_pixels
    assert native.dispatch(guarded)
    assert target.events[:2] == [(170, 215), "down"] and target.events[-2:] == [(200, 230), "up"]


@pytest.mark.parametrize(('zone', 'kind', 'destination'), [
    ('shop', 'buy', 'drop:hand'), ('board', 'sell', 'drop:sell'),
])
def test_recruit_drag_checks_selected_and_neighbor_slots_at_press(monkeypatch, zone, kind, destination):
    from dataclasses import replace

    from PIL import Image, ImageDraw

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    monkeypatch.syspath_prepend(str(root / 'tools/live_replay'))
    from geometry import Rectangle, plan
    from legacy_protocol.model import Action, Card, Kind, Observation, Phase
    from live_capture import CaptureBinding, ClientCapture
    from model_actions import Intent
    from transactions import Transaction
    from window_driver import WindowsGestureDriver

    controller = 2 if zone == 'shop' else 1
    cards = tuple(Card(eid, 'SAME_CARD', zone='PLAY', controller=controller, position=slot)
                  for slot, eid in enumerate((42, 43, 44), 1))
    action = Action(Kind(kind), source=43, option_id=4)
    bound_cards = tuple((c.entity_id, c.position, c.card_id) for c in cards)
    regions = {f'entity:{c.entity_id}': Rectangle(25 + c.position * 35, 22, 20, 24) for c in cards}
    regions[destination] = Rectangle(90, 100, 35, 20)
    image = Image.new('RGB', (220, 160), '#222222')
    for box in regions.values():
        ImageDraw.Draw(image).line((box.x, box.y, box.x + 12, box.y + 12), fill='#dddddd')
    binding = CaptureBinding('stream', 'game', 'power-1', '258741', 4, 0, 130, 'recruit', 2, None, (), 0,
                             **{f'{zone}_count': 3})
    rendered = {zone: dict(ready=True, observed=bound_cards, expected=bound_cards)}
    capture = ClientCapture(image, binding, dict(window=7, origin=(10, 20)), 5., 5.01, rendered)
    observation = Observation(game_id='power-1', build='258741', revision=4, log_position=130,
                              mode='GT_BATTLEGROUNDS', phase=Phase.RECRUIT, local_player_id=1, turn=2,
                              actions=(action,), **{zone: cards})
    transaction = Transaction.bind('stream', observation, action, '37.2.0.258741', match_token='game')
    with pytest.raises(ValueError, match='visual evidence for its source row'):
        plan(Intent(8, action), transaction, observation, capture.frame(regions), foreground=7, now=5.02)
    frame = capture.frame(regions, **{zone: cards})
    gesture = plan(Intent(8, action), transaction, observation, frame, foreground=7, now=5.02)
    assert gesture.start == regions['entity:43'].center and gesture.end == regions[destination].center
    assert [sample.region for sample in gesture.press_samples] == [regions[f'entity:{c.entity_id}'] for c in cards]

    pixels = image.copy()

    def grab(*, bbox, all_screens):
        x, y, right, bottom = bbox
        return pixels.crop((x - 10, y - 20, right - 10, bottom - 20))

    driver = WindowsGestureDriver(None, None, None, grab=grab)
    assert driver.unchanged_at_press(gesture)
    neighbor = regions['entity:44']
    ImageDraw.Draw(pixels).point((neighbor.x + 2, neighbor.y), fill='#ffffff')
    assert not driver.unchanged_at_press(gesture)

    displaced = (bound_cards[0], (44, 2, 'SAME_CARD'), (43, 3, 'SAME_CARD'))
    stale = replace(capture, rendered_zones={zone: {**rendered[zone], 'observed': displaced}})
    with pytest.raises(ValueError, match='entities and client playback do not agree'):
        stale.frame(regions, **{zone: cards})


def test_capture_brackets_pixels_with_window_and_log_and_limits_recording(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from dataclasses import replace

    image_type = pytest.importorskip("PIL.Image")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "desktop"))
    monkeypatch.syspath_prepend(str(root / "tools/live_replay"))
    from geometry import Rectangle
    from live_capture import CaptureBinding, CaptureJournal, capture_client

    class View:
        snapshot = {"window": 7, "process_id": 17, "origin": (-20, 100), "width": 50, "height": 40,
                    "foreground": True, "physical_pixels": True, "dpi": 144}
        uncovered = True

        def current(self):
            return self.snapshot.copy()

        def clear_for_capture(self, snapshot):
            return self.uncovered and snapshot["foreground"]

        def physical_coordinates(self):
            return nullcontext(True)

    class Log:
        binding = CaptureBinding("stream", "match", "power-2", "258741", 9, 0, 140,
                                 "recruit", 6, None, (), 11)
        playback_ready = True

        def capture_binding(self, *, refresh=True):
            return self.binding

        def capture_layout(self, binding):
            assert binding == self.binding
            expected = tuple((slot + 40, slot, "MINION") for slot in range(1, binding.hand_count + 1))
            return {"hand": {"ready": self.playback_ready, "cursor": binding.cursor,
                             "expected": expected, "observed": expected if self.playback_ready else ()}}

    view, log = View(), Log()
    image = image_type.new("RGB", (50, 40), (20, 30, 210))

    def pixels(**bounds):
        assert bounds == {"bbox": (-20, 100, 30, 140), "all_screens": True}
        return image

    accepted, reason = capture_client(view, log, log.binding, grab=pixels, clock=lambda: 9.)
    assert reason == "paired" and accepted.binding is log.binding
    proof = accepted.frame({"entity:40": Rectangle(10, 10, 10, 12)}, selected=(40,))
    assert (proof.match_token, proof.log_position, proof.viewport, proof.origin) == ("match", 140, (50, 40), (-20, 100))
    assert (proof.process_id, proof.dpi) == (17, 144)
    assert proof.selected == (40,)
    assert accepted.rendered_zones["hand"]["capture_consistent"]
    with pytest.raises(ValueError, match="outside the captured client"):
        accepted.frame({"entity:40": Rectangle(50, 10, 10, 12)})

    def shift(**bounds):
        result = pixels(**bounds)
        view.snapshot = {**view.snapshot, "origin": (-19, 100)}
        return result

    assert capture_client(view, log, log.binding, grab=shift)[1] == "client_pixels_changed_during_capture"
    view.snapshot = accepted.viewport

    def advance(**bounds):
        log.binding = replace(log.binding, cursor=log.binding.cursor + 1)
        return pixels(**bounds)

    assert capture_client(view, log, accepted.binding, grab=advance)[1] == "log_cursor_changed_during_capture"
    assert capture_client(view, log, accepted.binding, grab=pixels)[1] == "awaiting_paired_log"
    assert capture_client(view, log, log.binding, grab=pixels, clock=iter((9., 9.2, 9.36)).__next__)[1] == "client_capture_expired"

    def during_playback(**bounds):
        result = pixels(**bounds)
        log.playback_ready = True
        return result

    log.playback_ready = False
    transition, reason = capture_client(view, log, log.binding, grab=during_playback, clock=lambda: 9.)
    assert reason == "paired" and not transition.rendered_zones["hand"]["capture_consistent"]
    view.uncovered = False
    assert capture_client(view, log, log.binding, grab=pixels)[1] == "client_pixels_not_clear"
    journal = CaptureJournal(tmp_path / "captures", max_frames=4)
    assert journal.save(transition)["layout_rows_ready"] == []
    assert journal.save(transition) is None
    assert journal.due(log.binding, viewport=view.snapshot, rendered_zones=log.capture_layout(log.binding))
    view.uncovered = True
    settled, reason = capture_client(view, log, log.binding, grab=pixels, clock=lambda: 9.1)
    assert reason == "paired"
    metadata = journal.save(settled)
    assert hashlib.sha256(Path(metadata["capture_path"]).read_bytes()).hexdigest() == metadata["capture_sha256"]
    assert metadata["capture_binding"]["cursor"] == 141
    assert metadata["rendered_zones"]["hand"]["capture_consistent"]
    assert metadata["layout_rows_ready"] == [("hand", 11)]
    assert journal.save(settled) is None
    moved_dpi = replace(settled, viewport={**settled.viewport, "dpi": 192})
    assert journal.save(moved_dpi)["layout_rows_ready"] == [("hand", 11)]
    extended = log.binding = replace(log.binding, hand_count=12)
    assert journal.save(replace(settled, binding=extended)) is None
    real_layout = log.capture_layout(extended)
    real_layout["hand"]["capture_consistent"] = True
    assert journal.save(replace(settled, binding=extended, rendered_zones=real_layout))["layout_rows_ready"] == [("hand", 12)]
    assert not journal.due(replace(extended, request=19))
    capped = CaptureJournal(tmp_path / "tiny", max_bytes=2)
    assert capped.save(accepted) is None and not capped.due(accepted.binding) and not capped.directory.exists()

    # The normal desktop monitor must wait while no match is aligned and then
    # publish the bounded screenshot together with the associated log row.
    from queue import SimpleQueue
    import hsrl_live

    view.uncovered = True
    fresh = accepted.binding
    log.binding = None
    samples = iter((None, fresh, fresh))

    def poll():
        log.binding = next(samples)
        return {"status": "fixture", "lines": log.binding.cursor if log.binding is not None else 0}

    monkeypatch.setattr(log, "poll", poll, raising=False)
    path = tmp_path / "desktop-watch.jsonl"
    monkeypatch.setattr(hsrl_live, "LiveLog", lambda _directory: log)
    monkeypatch.setattr(hsrl_live, "ClientWindow", lambda _directory: view)
    monkeypatch.setattr(hsrl_live.Runner, "evidence_path", staticmethod(lambda _mode: path))
    monkeypatch.setattr(hsrl_live, "capture_client", lambda client, observer, binding:
                        capture_client(client, observer, binding, grab=pixels))
    runner = hsrl_live.Runner(SimpleQueue())
    calls = iter((False, False, True))

    def wait(_interval):
        if next(calls):
            runner.stop.set()

    monkeypatch.setattr(runner.stop, "wait", wait)
    runner.watch(tmp_path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["lines"] == 0 and "capture_path" not in rows[0]
    receipts = [row for row in rows if "capture_path" in row]
    assert len(receipts) == 1 and receipts[0]["lines"] == receipts[0]["capture_binding"]["cursor"] == 140
    assert len(list(path.with_name(path.stem + "-frames").glob("*.png"))) == 1


@pytest.mark.parametrize("terminal_drawable", [True, False])
def test_single_match_monitor_finishes_only_its_tracked_match(monkeypatch, tmp_path, terminal_drawable):
    from dataclasses import replace
    from queue import SimpleQueue

    image_type = pytest.importorskip("PIL.Image")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))
    import hsrl_live
    from live_capture import CaptureBinding, ClientCapture

    opened = CaptureBinding("stream", "selected", "power-2", "258741", 9, 0, 140, "recruit", 1, None, (), 0)
    settlement = replace(opened, phase="settlement", outcome="won", cursor=411)
    closed = replace(settlement, phase="game_over", cursor=413)
    old = replace(closed, match="old", game_id="power-1", cursor=95)
    other = replace(closed, match="other", game_id="power-3", cursor=520)
    viewport = {"width": 30, "height": 20}
    samples = iter((old, opened, settlement, other, closed, closed))

    class Log:
        def poll(self):
            self.binding = next(samples)
            return {"status": "fixture", "terminal_log_confirmed": self.binding.phase == "game_over"}

        def capture_binding(self, *, refresh):
            assert not refresh
            return self.binding

        def capture_layout(self, _binding):
            return None

    class Window:
        def current(self):
            return viewport

    image = image_type.new("RGB", (30, 20))

    def capture(_client, _log, binding):
        assert binding.match == "selected"
        if binding.phase == "game_over" and not terminal_drawable:
            return None, "client_pixels_not_clear"
        return ClientCapture(image, binding, viewport, 0, 0.1), "paired"

    path = tmp_path / "single-watch.jsonl"
    messages = SimpleQueue()
    runner = hsrl_live.Runner(messages)
    terminal_times = iter((0., 14., 16.))
    monkeypatch.setattr(hsrl_live, "monotonic", lambda: next(terminal_times))
    monkeypatch.setattr(hsrl_live, "LiveLog", lambda _directory: Log())
    monkeypatch.setattr(hsrl_live, "ClientWindow", lambda _directory: Window())
    monkeypatch.setattr(hsrl_live, "capture_client", capture)
    monkeypatch.setattr(runner, "evidence_path", lambda _mode: path)
    monkeypatch.setattr(runner.stop, "wait", lambda _interval: False)
    runner.run(hsrl_live.CLIENT, False, tmp_path)

    events = []
    while not messages.empty():
        events.append(messages.get_nowait())
    assert events[1]["status"] == "等待下一局开始"
    assert events[-1] == {"done": True, "status": "单局监看完成，已保存配对结算画面" if terminal_drawable
                          else "单局日志已确认结束，未取得配对结算画面"}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    frames = [row["capture_binding"] for row in rows if "capture_path" in row]
    assert {frame["match"] for frame in frames} == {"selected"}
    assert [frame["phase"] for frame in frames] == ["recruit", "settlement"] + (["game_over"] if terminal_drawable else [])

def test_crowded_hand_hover_requires_lifted_expected_title_and_verified_copy(monkeypatch):
    from types import SimpleNamespace
    from PIL import Image, ImageDraw

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import Blocked
    from legacy_client.live.frame_gate import FrameGate
    from legacy_client.live.hand_hover import badge_row_present

    before = Image.new('RGB', (2560, 1600), 'black')
    lifted = before.copy()
    ImageDraw.Draw(lifted).rectangle((1000, 830, 1870, 1300), fill='white')
    profile = json.loads((Path(__file__).resolve().parents[1] / 'desktop/legacy_client/258741.json').read_bytes())
    gate = FrameGate(SimpleNamespace(), profile, sleep=lambda _: None)
    gate.last_frame = before
    gate.admitted_binding = SimpleNamespace(kind='play', source=8)
    cards = [dict(entity_id=i, position=i, name=str(i)) for i in range(1, 10)]
    cards[7]['name'], cards[8]['name'] = '护甲储备', '谋私悬赏令'
    data = dict(client=dict(hand=cards))
    point = tuple(a/b for a,b in zip(profile['crowded_hand_grips']['9'][7], before.size))
    assert abs(point[0]*2560 - 1499) > 30
    names = iter(['谋私悬赏令', '护甲储备'])
    gate.hand_ocr = SimpleNamespace(locate=lambda _: [])
    gate.end_ocr = SimpleNamespace(locate=lambda _: [dict(text=next(names), confidence=.99, point=(.50,.50))])
    gate._recheck_capture = lambda *_: (lifted, None)
    moved = []
    corrected = gate.locate_hand_press(data, point, moved.append)
    assert len(moved) == 1 and corrected == moved[0] and corrected != point
    assert gate.last_hand_proof['entity'] == 8
    gate.end_ocr = SimpleNamespace(locate=lambda _: [dict(text='谋私悬赏令', confidence=.99, point=(.50,.50))])
    with pytest.raises(Blocked, match='no mouse down'):
        gate.locate_hand_press(data, point, lambda _: None)
    gate.end_ocr = SimpleNamespace(locate=lambda _: [dict(text='护甲储备', confidence=.99, point=(.50,.50))])
    gate._recheck_capture = lambda *_: (before, None)
    with pytest.raises(Blocked, match='no mouse down'):
        gate.locate_hand_press(data, point, lambda _: None)
    cards[8]['name'] = cards[7]['name']
    assert not badge_row_present(before, profile['crowded_hand_badges']['9'])
    with pytest.raises(Blocked, match='ordinal'):
        gate.locate_hand_press(data, point, lambda _: None)
    cards[8]['name'] = ''
    with pytest.raises(Blocked, match='ordinal'):
        gate.locate_hand_press(data, point, lambda _: None)
    cards[7]['card_type'] = 'BATTLEGROUND_SPELL'
    gate.admitted_binding = SimpleNamespace(kind='play', source=8, target=9)
    with pytest.raises(Blocked, match='release target'):
        gate.locate_hand_press(data, point, lambda _: None)
