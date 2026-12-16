from pathlib import Path

import pytest


@pytest.fixture
def live(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))


def test_search_screen_and_unacknowledged_start(live):
    from legacy_client.live.contracts import Blocked
    from legacy_client.live.lobby import LobbyFlow

    def row(text, point):
        return dict(text=text, confidence=1., point=point)

    search = [row("搜寻对手", (.5,.3)), row("取消", (.8,.8))]
    lobby = [row("酒馆战棋", (.5,.06)), row("开始", (.8,.8))]
    flow = LobbyFlow()
    assert flow.inspect(search, "window", 0) is None and flow.search_seen
    assert flow.inspect(search, "window", 300) is None
    # Returning from a pre-existing queue permits a fresh two-frame proof.
    assert flow.inspect(lobby, "window", 301) is None
    action = flow.inspect(lobby, "window", 302)
    assert action.kind == "start"
    flow.commit(action, 302)
    assert flow.inspect(lobby, "window", 303) is None
    assert flow.inspect(lobby, "window", 317) is None
    with pytest.raises(Blocked, match="client did not enter matchmaking"):
        flow.inspect(lobby, "window", 318)


def test_same_session_network_queue_veto_ends_on_cancel_or_stale_update(live,tmp_path):
    from datetime import datetime
    import os
    from legacy_client.live.startup import recent_matchmaking

    now = datetime(2026, 12, 8, 5, 41, 35).timestamp()
    ctx = {'signature': (str(tmp_path / 'Power.log'),)}
    log = tmp_path / 'GameNetLogger.log'
    line = 'I 05:41:34.6480714 GameMgr.ChangeFindGameState() - state: BNET_QUEUE_UPDATED, previous state: BNET_QUEUE_UPDATED\n'
    log.write_text(line)
    os.utime(log, (now, now))
    assert recent_matchmaking(ctx, now)
    assert not recent_matchmaking(ctx, now + 61)
    log.write_text(line + 'I 05:41:35.0000000 GameMgr.ChangeFindGameState() - state: CLIENT_CANCELED, previous state: BNET_QUEUE_UPDATED\n')
    os.utime(log, (now, now))
    assert not recent_matchmaking(ctx, now)


def test_crew_row_requires_owned_source_and_all_six_rails(live):
    from legacy_client.live.choice_ui import crew_offer_row

    cards = [dict(card_type="MINION", entity_id=i) for i in (1,2,3)]
    data = dict(local_player_id=7, choices=cards, board=[dict(entity_id=10, card_id="BG34_Giant_074t")],
                interaction=dict(source_entity=10, owner=7, mode="choice", choice_type="GENERAL",
                                 min_select=1, max_select=1))
    proof = dict(visible=True, rails=[[1.,1.]]*3,
                 evidence="paired_straight_discovery_rails_at_every_calibrated_hit;golden frames allowed")
    assert crew_offer_row(data,proof)
    assert not crew_offer_row(dict(data,board=[]),proof)
    assert not crew_offer_row(data,dict(proof,rails=[[1.,1.],[.5,1.],[1.,1.]]))
    assert not crew_offer_row(dict(data,local_player_id=6),proof)
    assert not crew_offer_row(dict(data,choices=[dict(c, card_type='SPELL') for c in cards]),proof)


def test_adaptive_row_requires_distinct_ordered_card_edges(live):
    import numpy as np
    from legacy_client.live.choice_ui import adaptive_rails

    mask = np.zeros((600, 1000), dtype=np.uint8)
    hits = [(.30, .42), (.50, .42), (.70, .42)]
    for left, right in [(224, 376), (424, 576), (624, 776)]:
        mask[190:347, [left, right]] = 255
    assert adaptive_rails(mask, hits, 1000, 600, 1)['visible']
    mask[:, 776] = 0
    assert not adaptive_rails(mask, hits, 1000, 600, 1)['visible']


@pytest.mark.parametrize('batch,offer_id', [
    ('044913-889588', 7), ('051429-208885', 9), ('062001-313161', 8)])
def test_obscured_night_market_only_moves_pointer(live, monkeypatch, batch, offer_id):
    import json
    from types import SimpleNamespace
    from PIL import Image
    from legacy_client.live.contracts import Blocked
    from legacy_client.live.frame_gate import FrameGate
    from live_session import RELEASE

    monkeypatch.syspath_prepend(str(RELEASE / 'ocr-site'))
    root = Path(__file__).resolve().parents[1]
    proof = root / 'runs/live/client/artifacts/runs' / ('20261208-' + batch) / 'match-0001/visual-evidence'
    frame = proof / f'choice-wait-{offer_id}.jpg'
    if not frame.exists():
        pytest.skip('private night market image unavailable')
    client = json.loads(frame.with_suffix('.json').read_bytes())['client']
    moves = []
    with Image.open(frame) as image:
        gate = SimpleNamespace(capture_direct=lambda s: (image, 'window', 10),
                               backend=SimpleNamespace(leave_choice_hover=moves.append),
                               save_choice_wait=lambda *args: None)
        with pytest.raises(Blocked, match='visible Timewarp row'):
            FrameGate.direct_market_frame(gate, dict(client=client))
    assert gate.last_choice_probe['chronum_visible'] and moves == ['window']


@pytest.mark.parametrize('continuous', [False, True])
@pytest.mark.parametrize('safe,expected_games', [(True, 2), (False, 1)])
def test_desktop_batch_preserves_failed_receipt_and_counts_only_safe_terminals(
        live, monkeypatch, tmp_path, safe, expected_games, continuous):
    import json
    from types import SimpleNamespace
    from legacy_client.live import operator_control, practical, startup

    out = tmp_path / 'artifacts/runs/batch'
    out.mkdir(parents=True)
    (out / 'command.json').write_text('{}')
    profile = tmp_path / 'profile.json'
    profile.write_text('{}')
    control = SimpleNamespace(completed=0, poll=lambda: 'stop' if continuous and control.completed>=2 else 'run',
                              publish=lambda *a: None)
    monkeypatch.setattr(operator_control, 'OperatorControl', lambda path: control)
    monkeypatch.setattr(startup, 'wait_for_match', lambda *args, **kwargs: None)
    def finish(root, args):
        match = Path(args.out)
        assert match.name in ('match-0001','match-0002')
        match.mkdir()
        args.lobby_reader = object()
        (match / 'result.json').write_text('{"terminal":true,"terminal_proof":"WON"}')
        (match / 'exit.json').write_text('{"archive_complete":true}')
        return 0
    monkeypatch.setattr(practical, '_one_game', finish)
    def check(match, result):
        passed = match.name.endswith('0002')
        return dict(passed=passed, safe_terminal=safe, errors=[] if passed else ['audit failure'])
    monkeypatch.setattr(practical, 'check_match', check)
    args = SimpleNamespace(out=str(out), games=0 if continuous else 2, no_queue=False, desktop_control=True, shadow=False,
                           preloaded_policy=SimpleNamespace(action_profile='37.2-hsrl'),
                           preloaded_backend=None, profile=profile)
    assert practical._autoplay_locked(tmp_path, args) == (0 if safe else 2)
    assert control.completed == (2 if safe else 0)
    rows = json.loads((out / 'matches.json').read_bytes())
    assert len(rows) == expected_games and rows[0]['exit_code'] == 2
    assert not json.loads((out / 'match-0001/acceptance.json').read_bytes())['passed']


def test_repeated_magnet_requires_matching_existing_effect_and_host(live):
    from legacy_client.live.legacy_protocol.power import Entity, PowerState, Kind

    state = PowerState(3)
    atk, hp = 'TAG_SCRIPT_DATA_NUM_1', 'TAG_SCRIPT_DATA_NUM_2'
    state.entities[5] = Entity(5,'BG26_146',tags={'MAGNETIC':'1',atk:'9'})
    effect = state.entities[7] = Entity(7,'BG26_146e2',tags=dict(
        MAGNETIC='1', CARDTYPE='ENCHANTMENT', CONTROLLER='3', ZONE='PLAY', ATTACHED='9'))
    root = dict(kind=Kind.PLAY, source=5, submission={'source':5},
                zone_transitions=[(5,'PLAY','SETASIDE')],
                entity_changes=[(5,atk,'','9'),(7,atk,'2','4'),(7,hp,'2','4')])
    assert state._stacked_magnetic_attachment(root)==(7,9)
    effect.tags['ATTACHED']='10'
    assert state._stacked_magnetic_attachment(root) is None
    effect.tags['ATTACHED']='9'
    effect.card_id='BG26_146e3'
    assert state._stacked_magnetic_attachment(root) is None


def test_targeted_activation_swap_requires_one_verified_move(live, tmp_path):
    from types import SimpleNamespace
    from legacy_client.live.contracts import Binding, Decision
    from legacy_client.live.controller import Controller, activation_context

    policy = SimpleNamespace(direct_dispatch=True,action_profile='37.2-hsrl')
    ctrl = Controller(policy,None,None,tmp_path,practical=True,clock=lambda:1.)
    def board(*ids):
        return [dict(entity_id=i) for i in ids]
    old = dict(local_player_id=7,turn=12,board=board(8,9,10),gold=14,log_position=40)
    before = dict(client=old,game_id='g',options=[dict(id=4,entity=10,error='NONE',targets=[])])
    b = Binding(24,'activate',source=9,target=10,option_id=2,targets=(8,10))
    dec = Decision('g',1,'s',24,b,'a','b')
    assert activation_context(b,before)
    ctrl.pending = (dec,before,0.)
    ctrl.direct_released = .1
    send = dict(owner=7,source=10,position=2,target=0,sub_option_id=-1,option_id=4,log_position=41)
    new = dict(old,ready=True,phase='recruit',client_submission_position=41,board=board(8,10,9))
    after = dict(client=new,game_id='g',recovery_submissions=[send],recovery_options_position=55)
    assert ctrl.poll_pending(after)=='waiting_receipt'
    new['resolutions']=[dict(kind='reorder',complete=True,scope='board',block_type='MOVE_MINION',
                             source=10,submission=send,started_at_log_position=43,log_position=48,
                             post_state=dict(board=new['board']))]
    assert ctrl.reconcile_activation_swap(dec,before,dict(after,game_id='other'),0.) is None
    assert ctrl.reconcile_activation_swap(dec,before,dict(after,recovery_submissions=[send,send]),0.) is None
    assert ctrl.poll_pending(after)=='reconciled_activation_swap'
    assert ctrl.pending is None and not ctrl.turn_counts
    assert ctrl.reconcile_activation_swap(dec,before,after,0.) is None

@pytest.mark.parametrize("build", ["258741", "260263", "260747"])
def test_verified_opening_copy_excludes_wrong_seat_late_and_partial_batches(live, monkeypatch, tmp_path, build):
    from legacy_client.live.logs import LogReader
    from legacy_client.live.legacy_protocol.power import Entity
    from legacy_client.live.combat_archive import public_opening, project_opening
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tools/live_replay"))
    reader = LogReader(tmp_path, player_id=1)
    state = reader.state
    state.build = build
    state.players = {1: 2, 3: 4}
    state.entities[2] = Entity(2, tags=dict(PLAYSTATE="PLAYING", TURN="6",
        BACON_CURRENT_COMBAT_PLAYER_ID="1", NEXT_OPPONENT_PLAYER_ID="3"))
    state.entities[4] = Entity(4, tags=dict(PLAYSTATE="PLAYING"))
    state.entities[20] = Entity(20, "TB_BaconShop_HERO_29", tags=dict(CARDTYPE="HERO", ZONE="PLAY",
        CONTROLLER="14", PLAYER_ID="3", BACON_COMBAT_PHASE_HERO="1", OPPONENT_SIDE_GHOSTLY="0"))
    tags = dict(CARDTYPE="MINION", ZONE="PLAY", ZONE_POSITION="1", ATK="8", HEALTH="12",
                TECH_LEVEL="2", CARDRACE="24", DIVINE_SHIELD="1", COPIED_FROM_ENTITY_ID="28")
    state.entities[30] = Entity(30, "BG32_822", tags=dict(tags, CONTROLLER="14"))
    state.entities[31] = Entity(31, "BG32_822", tags=dict(tags, CONTROLLER="1"))
    begin = "TAG_CHANGE Entity=GameEntity tag=3452 value=1"
    end = "TAG_CHANGE Entity=GameEntity tag=3452 value=0"
    assert public_opening(state, {31}) is None
    state.entities[2].tags["NEXT_OPPONENT_PLAYER_ID"] = "5"
    assert public_opening(state, {30}) is None
    state.entities[2].tags["NEXT_OPPONENT_PLAYER_ID"] = "3"
    reader._read_opening_copy(begin)
    reader._read_opening_copy("FULL_ENTITY - Creating ID=30 CardID=BG32_822")
    reader._read_opening_copy("BLOCK_START BlockType=TRIGGER")
    assert reader._opening_copy is None and not reader.seen_boards
    reader._attacked_turn = "6"
    reader._read_opening_copy(begin)
    assert reader._opening_copy is None
    reader._attacked_turn = None
    reader._read_opening_copy(begin)
    reader._read_opening_copy("FULL_ENTITY - Creating ID=30 CardID=BG32_822")
    reader._read_opening_copy(end)
    state.entities[30].tags["ATK"] = "100"
    remembered, = project_opening(reader.seen_boards[3], {"BG32_822": dict(races=["DRAGON"], tier=2)})
    assert (remembered["attack"], remembered["health"], remembered["shield_hits"]) == (8, 12, 1)
    assert reader.encounter_turns == {3: 6} and reader.last_opponent == 3



def test_targeted_free_activation_settled_on_options_boundary(live):
    from types import SimpleNamespace
    from legacy_client.live.contracts import Binding
    from legacy_client.live.verification import verify

    binding = Binding(25, "activate", source=7771, target=7786, option_id=18, targets=[7786, 7787])
    decision = SimpleNamespace(binding=binding)
    old_board = [dict(entity_id=7771, card_id="BG37_862", controller=5,
                      tags=dict(INTERACTABLE_OBJECT="1"))]
    post_board = [dict(entity_id=7771, card_id="BG37_862", controller=5,
                       tags=dict(INTERACTABLE_OBJECT="0"))]
    old_hand = [dict(entity_id=7786, card_id="BG28_503", controller=5,
                     tags=dict(TAG_SCRIPT_DATA_NUM_1="3"))]
    post_hand = [dict(entity_id=7786, card_id="BG28_503", controller=5,
                      tags=dict(TAG_SCRIPT_DATA_NUM_1="6"))]
    base = dict(mode="GT_BATTLEGROUNDS", turn=10, local_player_id=5, gold=4,
                log_position=203400, board=old_board, hand=old_hand, shop=[], controls=[])
    post = dict(base, log_position=203528, board=post_board, hand=post_hand)
    receipt = dict(
        kind="activate", block_type="PLAY", source=7771, target=7786, sub_option_id=None,
        complete=False, closed_by="next_options",
        started_at_log_position=203433, log_position=203528,
        submission=dict(log_position=203431, option_id=18, source=7771, owner=5,
                        sub_option_id=-1, target=7786, position=0),
        post_state=post,
        entity_changes=[
            [7771, "CARD_TARGET", "", "7786"],
            [7786, "TAG_SCRIPT_DATA_NUM_1", "3", "6"],
            [7771, "INTERACTABLE_OBJECT", "1", "0"],
        ],
    )
    before = dict(game_id="g1", revision=10, client=base, options=[])
    after = dict(game_id="g1", revision=20,
                 client=dict(post, client_task_list=None, options_pending=False, resolutions=[receipt]))
    assert verify(decision, before, after, allow_options_boundary=True) == "applied"
    # Without CARD_TARGET matching the bound target, it must stay pending.
    no_target = dict(receipt, entity_changes=[[7771, "INTERACTABLE_OBJECT", "1", "0"]])
    after_no_target = dict(after, client=dict(after["client"], resolutions=[no_target]))
    assert verify(decision, before, after_no_target, allow_options_boundary=True) == "pending"
