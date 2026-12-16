import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('kind,source', [('play', 5), ('magnetize', 4)])
def test_new_golden_inside_fan_waits_for_last_deal(tmp_path, monkeypatch, kind, source):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import Binding, Blocked
    from legacy_client.live.pipeline import LivePipeline

    now = [10.]
    monkeypatch.setattr('legacy_client.live.pipeline.time.monotonic', lambda: now[0])
    pipe = LivePipeline(None, None, None, {}, SimpleNamespace(direct_dispatch=True),
                        lambda: None, tmp_path, gate=SimpleNamespace())
    cards = [dict(entity_id=i) for i in range(7)]
    client = dict(game_id='g', turn=12, phase='recruit', hand=cards[:5])
    snap = dict(client=client, view=dict(pending=0), game_id='g')
    pipe.observe_recruit(client, now[0])
    client['hand'] = cards[1:6]
    cards[5]['tags'] = {'PREMIUM': '1'}
    pipe.observe_recruit(client, now[0])
    now[0] += .3
    client['hand'].append(dict(entity_id=6, card_id='TB_BaconShop_Triples_01'))
    pipe.observe_recruit(client, now[0])
    action = Binding(1, kind, source=source)
    for elapsed in (.56, 1.0):
        now[0] = 10.3 + elapsed
        pipe.observe_recruit(client, now[0])
        with pytest.raises(Blocked, match='golden hand layout'):
            pipe.check_recruit_timing(snap, action)
        pipe.check_recruit_timing(snap, Binding(2, 'buy', source=8))
    now[0] = 10.3 + pipe.TRIPLE_HAND_GRACE + .01
    pipe.observe_recruit(client, now[0])
    pipe.check_recruit_timing(snap, action)
    # An old golden in hand must not slow down a normal interior deal.
    now[0] += 2.
    client['hand'][2] = dict(entity_id=9)
    pipe.observe_recruit(client, now[0])
    pipe.check_recruit_timing(snap, Binding(3, 'play', source=9))


def test_choice_playback_evidence_separate_from_actionable_stall(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.incident_capture import IncidentCapture

    now = [0.]
    capture = IncidentCapture(tmp_path, None, clock=lambda: now[0])
    client = dict(game_id='g', turn=9, phase='choice',
                  interaction=dict(request_id=1, display_state='waiting'))
    controller = SimpleNamespace(halted=False, pending=None)

    def observe(t):
        now[0] = t
        return capture.observe('server snapshot or visual playback is pending',
                               client, controller, blocked=True)

    assert observe(0) is None
    assert json.loads(observe(12).read_bytes())['kind'] == 'choice_playback_wait'
    assert observe(14) is None
    client['interaction']['display_state'] = 'visible'
    assert observe(15) is None
    assert json.loads(observe(27).read_bytes())['kind'] == 'stalled'
    client['interaction']['request_id'] = 2
    assert observe(28) is None
    assert json.loads(observe(40).read_bytes())['kind'] == 'stalled'
