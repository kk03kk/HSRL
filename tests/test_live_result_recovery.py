import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


@pytest.fixture(autouse=True)
def desktop(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))


def shop_case(kind):
    binding = NS(kind=kind, source=11, option_id=4, branches=(), targets=(), target=None, sub_option_id=None)
    old = dict(local_player_id=1, log_position=50, turn=9, phase='recruit',
               mode='GT_BATTLEGROUNDS', ready=True, shop=[dict(entity_id=201, tags={})],
               controls=[dict(entity_id=11, controller=1, card_id='TB_BaconShopLockAll_Button')])
    send = dict(source=11, owner=1, option_id=4, sub_option_id=-1, target=0, log_position=51)
    root = dict(source=11, kind=kind, block_type='PLAY', complete=False, closed_by='next_options',
                started_at_log_position=52, log_position=100, submission=send)
    new = dict(old, resolutions=[root], log_position=105, client_submission_position=51)
    if kind == 'refresh':
        new['shop'] = [dict(entity_id=301, controller=9, zone='PLAY', tags={}),
                       dict(entity_id=303, controller=9, zone='PLAY', tags={'CREATOR':'302'})]
        root.update(post_state=dict(shop=new['shop']),
                    entity_changes=[(201,'ZONE','PLAY','REMOVEDFROMGAME'), (301,'CONTROLLER','1','9'),
                                    (302,'ZONE','PLAY','REMOVEDFROMGAME')])
    else:
        new['shop'] = [dict(entity_id=201, tags={'FROZEN':'1'})]
        root.update(entity_changes=[(11,'TAG_SCRIPT_DATA_NUM_1','','1')])
    return NS(binding=binding), dict(game_id='a',revision=1,client=old), dict(game_id='a',revision=2,client=new)


@pytest.mark.parametrize('kind', ['freeze','refresh'])
def test_partial_shop_receipt(kind):
    from legacy_client.live.verification import verify
    decision, before, after = shop_case(kind)
    client = after['client']
    root = client['resolutions'][0]
    def outcome():
        return verify(decision, before, after, require_playback=False, allow_options_boundary=True)
    assert verify(decision, before, after) == 'pending'
    assert outcome() == 'applied'
    client['client_submission_position'] = 102
    assert outcome() == 'pending'
    client['client_submission_position'] = 51
    root['submission']['option_id'] = 7
    assert outcome() == 'pending'
    root['submission']['option_id'] = 4
    if kind == 'refresh':
        client['shop'][1]['tags']['CREATOR'] = '301'
        assert outcome() == 'pending'
        client['shop'][1]['tags']['CREATOR'] = '302'
        root['entity_changes'].pop(0)
        assert outcome() == 'pending'
    else:
        client['shop'][0]['tags'].clear()
        assert outcome() == 'pending'
        client['shop'][0]['tags']['FROZEN'] = '1'
        root['entity_changes'] = [(12,'TAG_SCRIPT_DATA_NUM_1','','1')]
        assert outcome() == 'pending'


def test_one_decision_does_not_claim_subsequent_manual_refreshes():
    from legacy_client.live.acceptance import shop_button_receipt
    event = dict(source=11, option_id=4)
    first = NS(log_position=20, submission=dict(event, owner=1, target=0, sub_option_id=-1, log_position=10))
    second = NS(log_position=40, submission=dict(first.submission, log_position=30))
    assert shop_button_receipt([second,first],event,1) == [first]
    first.submission['option_id'] = 3
    assert shop_button_receipt([first,second],event,1) == []


def test_result_pages_recheck_after_each_click():
    from legacy_client.live.contracts import Blocked
    from legacy_client.live.lobby import LobbyFlow
    flow = LobbyFlow()
    for i, text in enumerate(['第二名！','第2名','点击继续','点击以继续','点击任意位置继续']):
        rows = [dict(text=text, confidence=.99, point=(.5,.7))]
        now = i*3.
        assert flow.inspect(rows, 'w', now, completed_gameplay=True) is None
        action = flow.inspect(rows, 'w', now+.25, completed_gameplay=True)
        assert action.kind == 'dismiss_result'
        flow.commit(action, now+.25)
        assert flow.inspect(rows, 'w', now+.8, completed_gameplay=True) is None
    with pytest.raises(Blocked, match='limit'):
        flow.inspect(rows, 'w', 20., completed_gameplay=True)
    assert flow.inspect([], 'w', 30., completed_gameplay=True) is None


def test_desktop_returns_during_audit_and_waits_before_next_match(monkeypatch,tmp_path):
    from threading import Event
    from legacy_client.live import operator_control, practical, startup
    out = tmp_path / 'artifacts/runs/batch'
    out.mkdir(parents=True)
    (out/'command.json').write_text('{}')
    profile = tmp_path/'profile.json'
    profile.write_text('{}')
    control = NS(completed=0, poll=lambda:'run', publish=lambda *a:None)
    monkeypatch.setattr(operator_control,'OperatorControl',lambda path:control)
    cursors = [object(),object()]
    started, lobby, finished = Event(), Event(), Event()
    returns = []
    def finish(root,args):
        if control.completed:
            assert finished.is_set() and args.lobby_reader is cursors[0]
        started.clear()
        lobby.clear()
        finished.clear()
        match = Path(args.out)
        match.mkdir()
        args.lobby_reader = cursors[control.completed]
        (match/'result.json').write_text(json.dumps(dict(terminal=True,terminal_proof='WON')))
        return 0
    def check(folder,result):
        started.set()
        assert lobby.wait(5)
        finished.set()
        return dict(passed=True)
    def wait(root,args,backend,profile,out,**kw):
        assert kw['return_lobby'] and started.wait(5)
        returns.append(args.lobby_reader)
        lobby.set()
    monkeypatch.setattr(practical,'_one_game',finish)
    monkeypatch.setattr(practical,'check_match',check)
    monkeypatch.setattr(startup,'wait_for_match',wait)
    args = NS(out=str(out),games=2,no_queue=False,desktop_control=True,shadow=False,profile=profile,
              preloaded_policy=NS(action_profile='37.2-hsrl'),preloaded_backend=None)
    assert practical._autoplay_locked(tmp_path,args) == 0
    assert returns == cursors and control.completed == 2
