import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


def test_manual_reconnect_to_next_model_decision(tmp_path):
    root = Path(__file__).resolve().parents[1]
    fixture = root/'runs/research/37.2-12005-live/manual-reconnect'
    if not fixture.is_dir():
        pytest.skip('private reconnect capture unavailable')
    # The desktop loads its signed native wheel in a fresh process. Other
    # simulator tests may already have loaded a different wheel of the same name.
    subprocess.run([sys.executable, __file__, str(tmp_path), str(fixture)], check=True, cwd=root)


def replay_reconnect(tmp_path, fixture):
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root/'desktop'), str(root/'tools/live_replay')]
    from live_session import LiveLog
    from release_deployment import OfficialDeployment, ReleasePolicy
    from legacy_client.live.actions import bind_actions
    from legacy_client.live.adaptive import AdaptiveProjector
    from legacy_client.live.contracts import Blocked
    from legacy_client.live.controller import Controller
    from legacy_client.live.logs import LogReader
    from legacy_client.live.pipeline import LivePipeline
    from legacy_client.live.policy import DesktopPolicy
    from legacy_client.live.practical import PracticalGeometry

    session = tmp_path/'Logs/Hearthstone_replay'
    session.mkdir(parents=True)
    def append(name, start, end):
        with (session/name).open('ab') as output, (fixture/name).open('rb') as source:
            output.writelines(line for line in source if start <= line[2:10] < end)

    def step(reader):
        while True:
            data = reader.poll()
            if reader.caught_up:
                return data

    reader = LogReader(tmp_path)
    reader.start_latest = True
    deployment = OfficialDeployment.open()
    policy = DesktopPolicy(ReleasePolicy(deployment.default_model(), deployment), deployment,
                           LiveLog(tmp_path, deployment=deployment))
    profile = json.loads((root/'desktop/legacy_client/258741.json').read_bytes())
    class ReplayProjector(AdaptiveProjector):
        def build_public(self, reader, data, *, now=None):
            return super().build_public(reader, data, now=reader.latest_time)

    projector = ReplayProjector(profile, policy.card_info)
    pipeline = LivePipeline(reader, projector, None, profile, policy, lambda: None, tmp_path, gate=SimpleNamespace())
    for name in ('Power.log', 'GameNetLogger.log'):
        append(name, b'11:36:00', b'11:37:40')
    first = step(reader)
    # The five tribes seen in the hero-selection screenshot, including Aberrations.
    races = ('ELEMENTAL','DEMON','ABERRATION','BEAST','QUILBOAR')
    projector.observe_lobby(first['game_id'], races)
    old = pipeline.project(first)
    pipeline.observe_recruit(first,0.)
    old.update(used_actions=0, remaining_actions=150, action_cap=150)
    old_decision = policy.decide(old, bind_actions(old))
    assert first['turn'] == 1 and first['network_match']
    append('GameNetLogger.log', b'11:37:40', b'11:38:04')
    stale = step(reader)
    assert reader.connection == 'restoring'
    with pytest.raises(Blocked, match='connection'):
        pipeline.project(stale)

    append('Power.log', b'11:37:40', b'11:38:04')
    new = step(reader)
    assert new['game_id'] != first['game_id']
    assert new['network_match'] == first['network_match'] and new['reconnected_setup']
    assert reader.connection == 'connected' and new['turn'] == 2 and new['gold'] == 4
    snap = pipeline.finish(pipeline.project(new), {})
    pipeline.observe_recruit(new,1.)
    assert pipeline.first_press_due
    assert tuple(sorted(races)) == projector.lobby_races
    snap.update(used_actions=0, remaining_actions=150, action_cap=150)
    # An old unconfirmed action is archived only on a proved later recruit.
    snap.update(recovery_options_turn=reader.state.options_turn, recovery_options_position=reader.state.options_position)
    ctrl = Controller(policy,None,None,tmp_path/'ledger',practical=True)
    ctrl.pending = (old_decision, old, 0)
    for override in ({'network_match':'other'}, {'local_player_id':-1}):
        assert not Controller.waiting_for_reconnect_turn(ctrl, dict(snap, client={**new, **override}))
    assert Controller.waiting_for_reconnect_turn(ctrl, dict(snap, client={**new, 'turn':1}))
    assert ctrl.pending is not None
    assert Controller.waiting_for_reconnect_turn(ctrl, snap)
    assert ctrl.pending is None
    archive, = (ctrl.out/'retired-stale').glob('*.json')
    assert 'prior outcome unknown' in json.loads(archive.read_bytes())['reason']
    bindings = ctrl._guarded_bindings(snap, bind_actions(snap))
    decision = policy.decide(snap, bindings)
    assert decision.game_id == new['game_id'] and decision.binding in bindings
    assert PracticalGeometry(profile).plan(decision,snap)


if __name__ == '__main__':
    replay_reconnect(Path(sys.argv[1]), Path(sys.argv[2]))
