"""Expanded Timewarp hands through the deployed client geometry and authorization."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def profile(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'desktop'))
    return json.loads((ROOT / 'desktop/legacy_client/258741.json').read_bytes())


def make_row(profile, count, *, removed=None, tiers=None):
    frame = Image.new('RGB', profile['client_size'], '#363021')
    draw = ImageDraw.Draw(frame)
    xs,ys = np.array(profile['crowded_hand_badges'][str(count)]).T
    for i, (x,y) in enumerate(zip(xs,ys)):
        if i == removed:
            continue
        if not (tiers[i] if tiers is not None else i%2==0):
            draw.ellipse((x-19,y-19,x+19,y+19), fill='#edaa24')
            draw.ellipse((x-9,y-9,x+9,y+9), fill='white')
        else:
            draw.rectangle((x-17,y-17,x+17,y+17), fill='#ae389d')
            draw.rectangle((x-5,y-5,x+5,y+5), fill='#f6b529')
    return frame,xs


def test_obscured_fan_unhovers_but_requires_a_fresh_complete_row(profile):
    from legacy_client.live.contracts import Binding, HandGripUnavailable
    from legacy_client.live.frame_gate import FrameGate

    frame,_=make_row(profile,8,removed=3)
    win=SimpleNamespace(dpi=profile['dpi'],token=lambda:'mock')
    parked=[]
    gate=FrameGate(SimpleNamespace(capture=lambda:(frame,win),leave_choice_hover=parked.append),profile)
    cards=[dict(entity_id=100+i,position=i+1,card_type='MINION') for i in range(8)]
    client=dict(hand=cards,board=[],shop=[],choices=[],phase='recruit')
    snap=dict(game_id='g',view=dict(pending=0),client=client,visual={},options=[],action_profile='37.2-hsrl')
    b=Binding(46,'play',source=100)
    with pytest.raises(HandGripUnavailable):
        gate.direct_admit(snap,None,b)
    assert parked==[win]
    frame,_=make_row(profile,8)
    assert gate.direct_admit(snap,None,b)['hand_source_proof']['entity']==100
    assert parked==[win]


@pytest.mark.parametrize('count', [11,12])
def test_expanded_hand_binding_admission_and_drag(profile,count):
    from legacy_client.live.actions import bind_actions
    from legacy_client.live.contracts import Blocked
    from legacy_client.live.frame_gate import FrameGate

    frame,xs = make_row(profile,count)
    hand = [dict(entity_id=100+i,position=i+1,card_id='DUPLICATE',card_type='MINION') for i in range(count)]
    client = dict(hand=hand,board=[],shop=[],choices=[],phase='recruit')
    options = [dict(id=i,entity=c['entity_id'],error='NONE',type='POWER') for i,c in enumerate(hand)]
    snapshot = dict(game_id='test',view=dict(pending=0),client=client,visual={},options=options,
                    action_profile='37.2-hsrl')
    gate = FrameGate(SimpleNamespace(capture=lambda: (frame,SimpleNamespace(
        dpi=profile['dpi'],token=lambda: 'mock'))),profile)
    bindings = bind_actions(snapshot)
    for slot,card in enumerate(hand):
        binding = next(b for b in bindings if b.action==46+slot*8)
        assert binding.source==card['entity_id']
        assert gate.supports_direct(snapshot,None,binding)
        visual = gate.direct_admit(snapshot,None,binding)
        assert visual['expanded_hand']['entities']==[c['entity_id'] for c in hand]
        plan = gate.geometry.plan(SimpleNamespace(binding=binding),dict(snapshot,visual=visual))
        assert plan[0][0]=='drag' and tuple(plan[0][1])==visual['hand_source_proof']['point']
        x = plan[0][1][0]*frame.width
        assert xs[slot] < x < (xs[slot+1] if slot+1<count else xs[slot]+xs[-1]-xs[-2])

    frame,_ = make_row(profile,count,removed=2)
    with pytest.raises(Blocked,match='complete client row'):
        gate.direct_admit(snapshot,None,binding)
    # Other gestures can proceed during hand animations.
    assert gate.geometry.plan(SimpleNamespace(binding=next(b for b in bindings if b.kind=='end')),snapshot)
    hand[-1]['position']-=1
    with pytest.raises(Blocked,match='slot order'):
        bind_actions(snapshot)


@pytest.mark.parametrize(('count','admitted'),[(10,3),(11,8),(12,8)])
def test_phase_matched_live_frames(profile,count,admitted):
    from legacy_client.live.hand_hover import calibrated_fan

    path=ROOT/'runs/live/37.2-expanded-hand/20261207-114128'
    samples=sorted(path.glob(f'T*-{count}-*.jpg'))
    if not samples:
        pytest.skip('private Timewarp hand captures unavailable')
    matched=0
    for sample in samples:
        hand=json.loads(sample.with_suffix('.json').read_bytes())['hand']
        assert [c['position'] for c in hand]==list(range(1,count+1))
        with Image.open(sample) as frame:
            valid=[n for n in range(7,13) if calibrated_fan(frame,profile,n)]
        assert valid in ([],[count])
        matched+=bool(valid)
    assert matched==admitted


def test_manual_play_shifts_last_entity_to_eleventh_slot(profile):
    from legacy_client.live.contracts import Binding
    from legacy_client.live.frame_gate import FrameGate

    path=ROOT/'runs/live/37.2-expanded-hand/20261207-114128'
    receipt=path/'manual-play-receipt.json'
    if not receipt.is_file():
        pytest.skip('private Timewarp play receipt unavailable')
    records=[r['text'] for r in json.loads(receipt.read_bytes())['records']]
    assert any('BlockType=PLAY' in line and 'id=2751 zone=HAND zonePos=11' in line for line in records)
    for sample,slot,entity,count in [('T6-12-114331572261',11,2751,12),('T6-11-114403065672',11,2750,11)]:
        client=json.loads((path/(sample+'.json')).read_bytes())
        assert client['hand'][slot-1]['entity_id']==entity
        if count==12:
            assert client['hand'][-1]['entity_id']==2750
        with Image.open(path/(sample+'.jpg')) as frame:
            window=SimpleNamespace(dpi=profile['dpi'],token=lambda:'offline')
            gate=FrameGate(SimpleNamespace(capture=lambda:(frame,window)),profile)
            snapshot=dict(game_id=client['game_id'],client=dict(client,board=[],shop=[],choices=[]),
                          visual={},view=dict(pending=0))
            binding=Binding(46+(slot-1)*8,'play',source=entity,position=0)
            visual=gate.direct_admit(snapshot,None,binding)
            plan=gate.geometry.plan(SimpleNamespace(binding=binding),dict(snapshot,visual=visual))
            assert plan[0][0]=='drag'
            assert [round(v*d) for v,d in zip(plan[0][1],frame.size)]==profile['crowded_hand_grips'][str(count)][slot-1]


@pytest.mark.parametrize('count',[11,12])
@pytest.mark.parametrize(('source','target'),[(2,9),(7,0)])
def test_held_hand_spell_rebinds_by_entity_and_parks_on_failed_release(profile,monkeypatch,count,source,target):
    from legacy_client.live.contracts import Binding,Blocked
    from legacy_client.live.frame_gate import FrameGate
    from legacy_client.live.timing import FAST
    from legacy_client.live.windows import NativeBackend

    backend=NativeBackend.__new__(NativeBackend)  # No Win32 I/O.
    window=SimpleNamespace(hwnd=1,rect=(0,0,*profile['client_size']),dpi=profile['dpi'],token=lambda:'offline')
    backend.window=lambda:window
    backend.u=SimpleNamespace(GetAsyncKeyState=lambda key:0x8000 if key==1 and backend.held else 0,
                              GetAncestor=lambda *_:1,WindowFromPoint=lambda _:1)
    backend.stopped=lambda:False
    backend._check=lambda _:None
    backend.clock=lambda:1.
    backend.sleep=lambda _:None
    backend.timing=FAST
    backend.held=False
    backend.deferred_park=None
    backend.pointer_ready_at=0.
    backend.pre_press=lambda _:None
    events=[]
    backend._event=lambda flags,point=None,*args,**kwargs:events.append((flags,point))
    gate=FrameGate(backend,profile)
    backend.held_hand_target=gate.held_hand_target
    cards=[dict(entity_id=i+20,position=i+1,card_type='SPELL',card_id='DUPLICATE') for i in range(count)]
    b=Binding(46+8*source,'play',source=cards[source]['entity_id'],target=cards[target]['entity_id'],
              targets=(cards[target]['entity_id'],),option_id=4)
    snapshot=dict(game_id='test',client=dict(hand=cards,board=[],shop=[],choices=[],phase='recruit'),
                  view=dict(pending=0),visual={},options=[dict(id=4,entity=b.source,error='NONE',has_targets=True,targets=[b.target])])
    tiers=[i%2==0 for i in range(count)]
    original,_=make_row(profile,count,tiers=tiers)
    closed,_=make_row(profile,count-1,tiers=tiers[:source]+tiers[source+1:])
    hidden,_=make_row(profile,count-1,removed=0,tiers=tiers[:source]+tiers[source+1:])
    backend.capture=lambda:(original,window)
    assert gate.supports_direct(snapshot,None,b)
    with pytest.raises(Blocked,match='authorization'):
        gate.direct_admit(dict(snapshot,options=[]),None,b)
    optional=dict(id=5,entity=b.source,error='NONE',has_targets=False,targets=[])
    with pytest.raises(Blocked,match='authorization'):
        gate.direct_admit(dict(snapshot,options=[*snapshot['options'],optional]),None,b)
    snapshot['visual']=gate.direct_admit(snapshot,None,b)
    plan=gate.geometry.plan(SimpleNamespace(binding=b),snapshot)

    def playback(frames):
        it=iter(frames)
        def capture(*,park_pointer):
            assert not park_pointer and backend.held
            return next(it),window
        backend.capture=capture
        events.clear()
        backend.execute(plan,snapshot)

    monkeypatch.setattr('legacy_client.live.target_ui.targeting_arrow',lambda _:False)
    playback([closed,closed])
    hit=backend.last_input_trace['hand_target']
    assert hit['entity']==b.target and hit['position']==target+1-(source<target) and hit['count']==count-1
    assert [f for f,_ in events if f in (2,4)]==[2,4] and not backend.held
    for frames in ([closed,hidden],[original,original,original]):
        with pytest.raises(Blocked,match='uniquely witnessed'):
            playback(frames)
        assert events[-2]==(0,(round(.82*2559),round(.68*1599))) and events[-1][0]==4
        assert not backend.held and 'hand_target' not in backend.last_input_trace
    monkeypatch.setattr('legacy_client.live.target_ui.targeting_arrow',lambda _:True)
    playback([original,original])
    assert backend.last_input_trace['hand_target']['position']==target+1
    assert backend.last_input_trace['hand_target']['count']==count


@pytest.mark.parametrize('count',[11,12])
def test_hand_target_battlecry_uses_post_placement_slot(profile,monkeypatch,count):
    from legacy_client.live.contracts import Binding,Blocked
    from legacy_client.live.frame_gate import FrameGate

    source=2
    cards=[dict(entity_id=i+101,position=i+1,card_type='MINION',card_id='target') for i in range(count)]
    cards[source]['card_id']='BG37_864'
    target=cards[-1]['entity_id']
    parent=Binding(46+source*8,'play',source=cards[source]['entity_id'],position=0,targets=(target,),option_id=1)
    request=dict(authority='pinned_server_option',owner=6,mode='target',request_id='target:decision',
                 source_entity=parent.source)
    select=Binding(30,'target',source=target,target=target,choice_id=request['request_id'])
    snapshot=dict(game_id='test',view=dict(pending=4),visual={},
                  target_preview=dict(source=cards[source],position=0),
                  client=dict(hand=cards,board=[],shop=[],choices=[cards[-1]],phase='recruit',
                              interaction=request,local_player_id=6))
    pending=(SimpleNamespace(binding=parent),snapshot,0)
    frame,_=make_row(profile,count-1)
    window=SimpleNamespace(dpi=profile['dpi'],token=lambda:'offline')
    gate=FrameGate(SimpleNamespace(capture=lambda:(frame,window)),profile)
    assert gate.supports_direct(snapshot,pending,select)
    monkeypatch.setattr('legacy_client.live.target_ui.targeting_arrow',lambda _:True)
    visual=gate.direct_admit(snapshot,pending,select)
    assert visual['expanded_hand']['entities']==[c['entity_id'] for c in cards if c['entity_id']!=parent.source]
    click=gate.geometry.plan(SimpleNamespace(binding=select),dict(snapshot,visual=visual))[0]
    assert click[0]=='click' and tuple(click[1])==visual['activation_target_hit']
    assert [round(v*d) for v,d in zip(click[1],frame.size)]==profile['crowded_hand_grips'][str(count-1)][-1]
    frame,_=make_row(profile,count)
    with pytest.raises(Blocked,match='complete client row'):
        gate.direct_admit(snapshot,pending,select)
    frame,_=make_row(profile,count-1)
    monkeypatch.setattr('legacy_client.live.target_ui.targeting_arrow',lambda _:False)
    # An occluded arrow does not change the pinned entity or the measured fan.
    assert gate.direct_admit(snapshot,pending,select)['activation_target_hit']==visual['activation_target_hit']


def test_target_locator_on_real_twelve_to_eleven_reflow(profile):
    """Replay only the geometry of a human minion play, not a live held spell."""
    from legacy_client.live.frame_gate import FrameGate
    from legacy_client.live.hand_hover import calibrated_fan

    root=ROOT/'runs/live/37.2-expanded-hand/20261207-114128'
    if not (root/'manual-play-receipt.json').is_file():
        pytest.skip('private hand reflow not installed')
    before=json.loads((root/'T6-12-114331572261.json').read_bytes())
    with Image.open(root/'T6-12-114331572261.jpg') as full, Image.open(root/'T6-11-114403065672.jpg') as closed:
        window=SimpleNamespace(dpi=profile['dpi'],token=lambda:'offline')
        gate=FrameGate(SimpleNamespace(capture=lambda *,park_pointer:(closed,window)),profile)
        row=dict(entities=[c['entity_id'] for c in before['hand']],drag=dict(
            source=2751,target=2750,badges=calibrated_fan(full,profile,12)))
        result=gate.held_hand_target(dict(client=before,visual=dict(expanded_hand=row,window_token='offline')))
        assert (result['entity'],result['count'],result['position'])==(2750,11,11)
