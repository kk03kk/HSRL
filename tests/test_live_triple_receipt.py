"""Regression for an Options-delimited triple in the 258741 client."""
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_t11_archived_buy_consumed_by_triple(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "desktop"))
    from legacy_client.live.verification import verify

    path = root / "runs/live/client/artifacts/runs/20261202-163335-406656/match-0001"
    if not (path / "overdue/1.json").exists():
        pytest.skip("private release match is not installed")
    with gzip.open(path / "decisions-full.jsonl.gz") as lines:
        row = next(r for raw in lines if (r := json.loads(raw)).get("sequence") == 180 and "snapshot" in r)
    before = row["snapshot"]
    binding = SimpleNamespace(**row["decision"]["binding"])
    decision = SimpleNamespace(binding=binding)
    client = json.loads((path / "overdue/1.json").read_bytes())["client"]
    receipt = next(r for r in client["resolutions"] if r["source"] == binding.source)
    assert receipt["complete"] is False and receipt["closed_by"] == "next_options"
    after = dict(game_id=before["game_id"], revision=client["revision"], client=client)

    def outcome():
        return verify(decision, before, after, require_playback=False, allow_options_boundary=True)

    assert outcome() == "applied"
    for key, value in (("target", 10199), ("option_id", 17), ("owner", 10),
                       ("log_position", before["client"]["log_position"])):
        with monkeypatch.context() as patch:
            patch.setitem(receipt["submission"], key, value)
            assert outcome() == "pending"
    with monkeypatch.context() as patch:
        patch.setitem(receipt, "entity_changes", [change for change in receipt["entity_changes"]
                      if not (change[1] == "COPIED_FROM_ENTITY_ID" and change[3] == "9295")])
        assert outcome() == "pending"


def test_discover_direct_press_requires_fresh_same_entity_and_unique_box(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "desktop"))
    from legacy_client.live import choice_ui
    from legacy_client.live.contracts import Blocked
    from legacy_client.live.frame_gate import FrameGate

    ids = [3901, 3902, 3903]
    row = dict(visible=True, kind=2, entities=ids,
               boxes=[(.187,.313,.168,.25),(.413,.313,.167,.25),(.638,.313,.167,.25)])
    gate = FrameGate.__new__(FrameGate)
    gate.profile = {}
    gate.admitted_binding = SimpleNamespace(kind="choose", source=3902)
    gate._recheck_capture = lambda *args: (object(), None)
    gate.highlight_moved = lambda *args: False
    snapshot = dict(client={}, visual=dict(choice_ui=row, discover_direct_hit=(.4965,.438)))
    monkeypatch.setattr(choice_ui, "inspect", lambda *args, **kwargs: row.copy())
    gate.recheck_choice(snapshot)
    for change in (dict(visible=False), dict(entities=ids[::-1]), dict(boxes=[row["boxes"][1]]*3)):
        monkeypatch.setattr(choice_ui, "inspect", lambda *args, **kwargs: dict(row, **change))
        with pytest.raises(Blocked):
            gate.recheck_choice(snapshot)


def test_archived_discover_accepts_dim_sibling_only(monkeypatch):
    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "desktop"))
    from live_session import RELEASE
    monkeypatch.syspath_prepend(str(RELEASE / "ocr-site"))
    pytest.importorskip("cv2")
    from legacy_client.live.choice_ui import inspect

    evidence = (root / "runs/live/client/artifacts/runs/20261203-000834-874499/match-0001"
                / "visual-evidence/choice-wait-5")
    if not evidence.with_suffix(".jpg").exists():
        pytest.skip("private release frame is not installed")
    profile = json.loads((root / "desktop/legacy_client/258741.json").read_bytes())
    data = json.loads(evidence.with_suffix(".json").read_bytes())["client"]
    with Image.open(evidence.with_suffix(".jpg")) as frame:
        assert inspect(frame, profile, data, selected_entity=3659)["dim_entity"] == 3660
        assert not inspect(frame, profile, data, selected_entity=3660)["visible"]


@pytest.mark.parametrize('family,run,offer,unready,expected_banner', [
    (2, '20261203-000834-874499', 'choice-wait-5.jpg',
     '20261203-080936-616555/match-0001/visual-evidence/choice-wait-5.jpg', True),
    (5, '20261203-084904-570710', '04.jpg',
     '20261203-084904-570710/match-0001/visual-evidence/choice-wait-2.jpg', False),
])
def test_discover_can_decide_during_effect_but_requires_two_card_proofs(monkeypatch, family, run, offer, unready, expected_banner):
    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    from live_session import RELEASE
    monkeypatch.syspath_prepend(str(RELEASE / 'ocr-site'))
    pytest.importorskip('cv2')
    from legacy_client.live.contracts import Binding, Blocked
    from legacy_client.live.frame_gate import FrameGate

    runs = root / 'runs/live/client/artifacts/runs'
    evidence=runs / run / 'match-0001/visual-evidence'
    ready_frame=evidence / offer
    unready_frame=runs / unready
    if not ready_frame.exists() or not unready_frame.exists():
        pytest.skip('private discovery frames are not installed')
    metadata=ready_frame.with_suffix('.json') if family==2 else unready_frame.with_suffix('.json')
    data = json.loads(metadata.read_bytes())['client']
    profile = json.loads((root / 'desktop/legacy_client/258741.json').read_bytes())
    snapshot = dict(game_id=data['game_id'], revision=data['revision'], client=data, view=dict(pending=family))
    binding = Binding(32, 'choose', source=data['choices'][2]['entity_id'], choice_id=data['interaction']['request_id'])
    window = SimpleNamespace(token=lambda: 'same-window', dpi=profile['dpi'])
    with Image.open(unready_frame) as effects, Image.open(ready_frame) as ready:
        backend = SimpleNamespace(timing=SimpleNamespace(name='fast-v1'), capture=lambda: (effects, window))
        gate = FrameGate(backend, profile)
        candidate, _ = gate.observe(snapshot)
        assert candidate['choice_ui']['discover_banner']==expected_banner and not candidate['admitted']
        with pytest.raises(Blocked, match='complete visible choice row'):
            gate.observe(snapshot, binding=binding, revalidate=True)
        backend.capture = lambda: (ready, window)
        admitted, _ = gate.observe(snapshot, binding=binding, revalidate=True)
        assert admitted['admitted'] and admitted['discover_entrance']
        gate.admitted_binding = binding
        stage = {**snapshot, 'visual': admitted}
        gate.recheck_choice(stage)
        backend.capture = lambda: (effects, window)
        with pytest.raises(Blocked, match='discover row or target changed'):
            gate.recheck_choice(stage)


def test_anchored_drag_checks_board_before_hover(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    from legacy_client.live.timing import FAST
    from legacy_client.live.windows import NativeBackend

    backend = NativeBackend.__new__(NativeBackend)
    window = SimpleNamespace(hwnd=1, rect=(0, 0, 2560, 1600), token=lambda: 'verified-window')
    backend.window = lambda: window
    backend.stopped = lambda: False
    backend.u = SimpleNamespace(GetAsyncKeyState=lambda _: 0, GetAncestor=lambda *_: 1, WindowFromPoint=lambda _: 1)
    backend._check = lambda _: None
    backend.clock = lambda: 1.
    backend.sleep = lambda _: None
    backend.timing = FAST
    backend.deferred_park = None
    backend.pointer_ready_at = 0.
    backend.held = False
    events = []
    backend._event = lambda flags, *args, **kwargs: events.append(flags)
    backend.pre_press = lambda _: events.append('check_board')
    backend.locate_hand_press = lambda *_: pytest.fail('anchored source hovered before board check')
    snapshot = dict(client={'hand': [{'entity_id': 1102}]}, visual={
        'window_token': 'verified-window', 'anchored_board_pose': (1098, 1180.)})
    backend.execute([('drag', (.4746, .9625), (.4609, .55)), ('move_pointer', (.96, .91))], snapshot)
    assert events[:3] == ['check_board', 0, 2]


def test_dense_hand_fixed_grips_on_archived_fans(monkeypatch):
    from PIL import Image, ImageDraw

    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'desktop'))
    from legacy_client.live.contracts import Binding, Blocked
    from legacy_client.live.frame_gate import FrameGate
    from legacy_client.live.hand_hover import calibrated_fan

    runs=root/'runs/live/client/artifacts/runs'
    dispatch='match-0001/visual-evidence/dispatch'
    latest=runs/'20261203-092139-811364'/dispatch
    wrong_pick=runs/'20261202-142219-739214'/dispatch
    samples=((latest,7),(latest,8),(wrong_pick,9),(latest,10),
             (wrong_pick,7),(wrong_pick,8),
             (runs/'20261202-163335-406656'/dispatch,7),
             (runs/'20261203-011734-152252'/dispatch,8))
    if not all((path/f'hand-{n}.jpg').is_file() for path,n in samples):
        pytest.skip('private hand frames are not installed')
    profile=json.loads((root/'desktop/legacy_client/258741.json').read_bytes())
    model=SimpleNamespace(timing=SimpleNamespace(name='fast-v1'))
    gate=FrameGate(model,profile)
    for dispatch_path,count in samples:
        with Image.open(dispatch_path/f'hand-{count}.jpg') as admitted:
            assert [n for n in range(7,11) if calibrated_fan(admitted,profile,n)]==[count]
            hand=[dict(entity_id=i,position=i,name='same-name') for i in range(1,count+1)]
            stage=dict(client=dict(hand=hand),visual={})
            gate.last_frame=admitted
            gate._recheck_capture=lambda *_: (admitted.copy(),None)
            for slot in range(1,count+1):
                gate.admitted_binding=Binding(0,'play',source=slot)
                point=tuple(x/d for x,d in zip(profile['crowded_hand_grips'][str(count)][slot-1],admitted.size))
                assert gate.locate_hand_grip(stage,point)==point
                assert stage['visual']['hand_source_proof']['entity']==slot
            assert gate.locate_hand_grip(stage,(point[0]+.01,point[1])) is None
            hand[-1]['position']-=1
            assert gate.locate_hand_grip(stage,point) is None
            hand[-1]['position']+=1
            erased=admitted.copy()
            x,y=profile['crowded_hand_badges'][str(count)][0]
            ImageDraw.Draw(erased).rectangle((x-20,y-20,x+20,y+20),fill='black')
            gate._recheck_capture=lambda *_: (erased,None)
            with pytest.raises(Blocked,match='hand fan moved'):
                gate.locate_hand_grip(stage,point)


def test_dense_hand_drag_can_press_without_hover_after_fixed_grip_proof(monkeypatch):
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'desktop'))
    from legacy_client.live.timing import FAST
    from legacy_client.live.windows import NativeBackend

    backend=NativeBackend.__new__(NativeBackend)
    window=SimpleNamespace(hwnd=1,rect=(0,0,2560,1600),token=lambda: 'verified-window')
    backend.window=lambda:window
    backend.stopped=lambda:False
    backend.u=SimpleNamespace(GetAsyncKeyState=lambda _:0,GetAncestor=lambda *_:1,WindowFromPoint=lambda _:1)
    backend._check=lambda _:None
    backend.clock=lambda:1.
    backend.sleep=lambda _:None
    backend.timing=FAST
    backend.deferred_park=None
    backend.pointer_ready_at=0.
    backend.held=False
    events=[]
    backend._event=lambda flags,*args,**kwargs:events.append(flags)
    backend.pre_press=lambda _:events.append('check_authority')
    backend.locate_hand_press=lambda *_:pytest.fail('verified grip should not run OCR hover')

    def identify(snapshot,point):
        events.append('check_fixed_grip')
        snapshot['visual']['hand_source_proof']={'entity':4902}
        return point

    backend.locate_hand_grip=identify
    stage=dict(visual={'window_token':'verified-window'})
    backend.execute([('drag',(835/2560,1485/1600),(.5,.55))],stage)
    assert events[:4]==['check_fixed_grip','check_authority',0,2]


def test_compact_discovery_accepts_visible_cards_before_they_finish_growing(monkeypatch):
    from PIL import Image

    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'desktop'))
    from live_session import RELEASE
    monkeypatch.syspath_prepend(str(RELEASE/'ocr-site'))
    pytest.importorskip('cv2')
    from legacy_client.live.contracts import Binding
    from legacy_client.live.frame_gate import FrameGate
    from legacy_client.live.choice_ui import inspect

    runs=root/'runs/live/client/artifacts/runs'
    match=runs/'20261203-084904-570710/match-0001'
    compact=match/'visual-evidence/dispatch/discover-3-waiting.jpg'
    full=match/'visual-evidence/dispatch/discover-3-ready.jpg'
    no_cards=runs/'20261203-080936-616555/match-0001/visual-evidence/choice-wait-5.jpg'
    if not all(p.exists() for p in (compact,full,no_cards)):
        pytest.skip('private discovery frames are not installed')
    with gzip.open(match/'decisions-full.jsonl.gz') as trace:
        record=next(row for raw in trace if (row:=json.loads(raw)).get('sequence')==16 and 'snapshot' in row)
    snapshot=record['snapshot']
    binding=Binding(**record['decision']['binding'])
    profile=json.loads((root/'desktop/legacy_client/258741.json').read_bytes())
    with Image.open(compact) as small, Image.open(full) as large, Image.open(no_cards) as empty:
        proof=inspect(small,profile,snapshot['client'],selected_entity=binding.source)
        assert proof['visible'] and proof['evidence'].startswith('aligned compact discovery frames')
        rejected=inspect(empty,profile,snapshot['client'],selected_entity=binding.source)
        assert rejected['discover_banner'] and not rejected['visible']
        window=SimpleNamespace(token=lambda: 'same-window',dpi=profile['dpi'])
        backend=SimpleNamespace(timing=SimpleNamespace(name='fast-v1'),capture=lambda: (small,window))
        gate=FrameGate(backend,profile)
        visual,_=gate.observe(snapshot,binding=binding,revalidate=True)
        assert visual['admitted'] and visual['discover_entrance']
        gate.admitted_binding=binding
        backend.capture=lambda: (large,window)
        gate.recheck_choice({**snapshot,'visual':visual})


def test_t12_archived_targeted_engineer_receipt(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "desktop"))
    from legacy_client.live.logs import LogReader
    from legacy_client.live.verification import verify

    path = root / "runs/live/client/artifacts/runs/20261203-000834-874499/match-0001"
    logs = tuple((path / "session-archives").glob("*/raw/*/Power.log"))
    if not logs:
        pytest.skip("private release match is not installed")
    overdue = json.loads((path / "overdue/1.json").read_bytes())
    binding = SimpleNamespace(**overdue["decision"]["binding"])
    receipt = next(r for r in overdue["client"]["resolutions"]
                   if r["source"] == binding.source and r["target"] == binding.target)
    with gzip.open(path / "decisions-full.jsonl.gz") as lines:
        before = next(row["snapshot"] for line in lines if "snapshot" in (row := json.loads(line))
                      and row["decision"]["stamp"] == overdue["decision"]["stamp"])

    reader = LogReader(path)
    reader.state.balanced_async_blocks = True
    anchor = logs[0].stat().st_mtime
    with logs[0].open(encoding="utf-8-sig") as stream:
        for line in stream:
            reader.feed(line.rstrip("\r\n"), anchor=anchor)
            if reader.state.power_lines == receipt["log_position"]:
                break
    live = reader.state.observe().to_dict()
    corrected = next(r for r in live["resolutions"] if r["log_position"] == receipt["log_position"])
    assert corrected["complete"] is False and corrected["closed_by"] == "next_options"
    assert corrected["post_state"]["gold"] == before["client"]["gold"] - 1

    observed = overdue["client"]
    after = dict(game_id=before["game_id"], revision=observed["revision"], client=observed)
    decision = SimpleNamespace(binding=binding)

    def outcome():
        return verify(decision, before, after, allow_options_boundary=True)

    assert outcome() == "pending"
    observed["resolutions"][observed["resolutions"].index(receipt)] = corrected
    assert outcome() == "applied"
    with monkeypatch.context() as patch:
        patch.setitem(corrected["submission"], "target", binding.target + 1)
        assert outcome() == "pending"
    with monkeypatch.context() as patch:
        patch.setitem(corrected["post_state"], "gold", before["client"]["gold"])
        assert outcome() == "pending"
    with monkeypatch.context() as patch:
        patch.setitem(corrected, "entity_changes", [])
        assert outcome() == "pending"


def test_t6_archived_tipper_caps_gold_and_finishes_without_resend(monkeypatch):
    from copy import deepcopy

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "desktop"))
    from legacy_client.live.logs import LogReader
    from legacy_client.live.verification import verify

    match = root / "runs/live/client/artifacts/runs/20261203-110112-022570/match-0001"
    power = next((match / "session-archives").glob("*/raw/*/Power.log"), None)
    if power is None:
        pytest.skip("private release match is not installed")
    stalled = json.loads((match / "unresolved-input.json").read_bytes())
    before = stalled["before"]
    decision = SimpleNamespace(binding=SimpleNamespace(**stalled["decision"]["binding"]))
    recorded = json.loads((match / "overdue/1.json").read_bytes())["client"]
    original = next(r for r in recorded["resolutions"]
                    if r["source"] == decision.binding.source and r["kind"] == "activate")
    reader = LogReader(match)
    reader.state.balanced_async_blocks = True
    anchor = power.stat().st_mtime
    with power.open(encoding="utf-8-sig") as stream:
        for line in stream:
            reader.feed(line.rstrip("\r\n"), anchor=anchor)
            if reader.state.power_lines == original["log_position"]:
                break
    client = reader.state.observe().to_dict()
    fresh = next(r for r in client["resolutions"] if r["log_position"] == original["log_position"])
    assert not fresh["complete"] and fresh["closed_by"] == "next_options"
    assert before["client"]["gold"] == 5 and fresh["post_state"]["gold"] == 4

    def outcome(receipt):
        snapshot = dict(game_id=before["game_id"], revision=client["revision"],
                        client=dict(client, resolutions=[receipt]))
        return verify(decision, before, snapshot, allow_options_boundary=True)

    assert outcome(original) == "pending"
    assert outcome(fresh) == "applied"
    for tag in ("INTERACTABLE_OBJECT", "NUM_RESOURCES_SPENT_THIS_GAME", "3148"):
        incomplete = dict(fresh, entity_changes=[change for change in fresh["entity_changes"] if change[1] != tag])
        assert outcome(incomplete) == "pending"
    wrong = deepcopy(fresh)
    wrong["submission"]["option_id"] += 1
    assert outcome(wrong) == "pending"
    wrong = deepcopy(fresh)
    wrong["submission"]["owner"] += 1
    assert outcome(wrong) == "pending"


def test_tipper_accepts_the_logged_same_source_option_alias(monkeypatch):
    from copy import deepcopy

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    from legacy_client.live.logs import LogReader
    from legacy_client.live.verification import verify

    match = root / 'runs/live/client/artifacts/runs/20261203-134516-993980/match-0001'
    power = next((match / 'session-archives').glob('*/raw/*/Power.log'), None)
    if power is None:
        pytest.skip('private release match is not installed')
    receipt = json.loads((match / 'unresolved-input.json').read_bytes())
    before = receipt['before']
    decision = SimpleNamespace(binding=SimpleNamespace(**receipt['decision']['binding']))
    reader = LogReader(match)
    reader.state.balanced_async_blocks = True
    anchor = power.stat().st_mtime
    with power.open(encoding='utf-8-sig') as stream:
        for line in stream:
            reader.feed(line.rstrip('\r\n'), anchor=anchor)
            if reader.state.power_lines == 57775:
                break
    client = reader.state.observe().to_dict()
    root_receipt = next(r for r in client['resolutions'] if r['source']==decision.binding.source
                        and r.get('submission',{}).get('log_position')==57608)
    assert (decision.binding.option_id, root_receipt['submission']['option_id']) == (4,3)
    assert (before['client']['gold'], root_receipt['post_state']['gold']) == (10,9)
    after = dict(game_id=before['game_id'], revision=client['revision'], client=dict(client,resolutions=[root_receipt]))
    assert verify(decision,before,after,allow_options_boundary=True) == 'applied'
    foreign = deepcopy(root_receipt)
    foreign['submission']['option_id'] = 99
    assert verify(decision,before,dict(after,client=dict(client,resolutions=[foreign])),allow_options_boundary=True) == 'pending'
    incomplete = deepcopy(root_receipt)
    incomplete['entity_changes'] = [c for c in incomplete['entity_changes'] if c[1]!='3148']
    assert verify(decision,before,dict(after,client=dict(client,resolutions=[incomplete])),allow_options_boundary=True) == 'pending'


def test_dragon_lord_recognizes_the_logged_same_source_activation(monkeypatch):
    from copy import deepcopy

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    from legacy_client.live.logs import LogReader
    from legacy_client.live.verification import verify

    match = root / 'runs/live/client/artifacts/runs/20261203-214238-509130/match-0001'
    power = next((match / 'session-archives').glob('*/raw/*/Power.log'), None)
    if power is None:
        pytest.skip('private release match is not installed')
    stalled = json.loads((match / 'unresolved-input.json').read_bytes())
    before = stalled['before']
    decision = SimpleNamespace(binding=SimpleNamespace(**stalled['decision']['binding']))
    reader = LogReader(match)
    reader.state.balanced_async_blocks = True
    anchor = power.stat().st_mtime
    with power.open(encoding='utf-8-sig') as stream:
        for line in stream:
            reader.feed(line.rstrip('\r\n'), anchor=anchor)
            if reader.state.power_lines == 147842:
                break
    client = reader.state.observe().to_dict()
    receipt = next(r for r in client['resolutions'] if r['source']==7940 and r['log_position']==147841)
    assert (decision.binding.option_id, receipt['submission']['option_id']) == (10, 9)
    assert (before['client']['gold'], receipt['post_state']['gold']) == (8, 6)
    assert not receipt['complete'] and receipt['closed_by'] == 'next_options'

    def outcome(effect):
        after = dict(game_id=before['game_id'], revision=client['revision'], client=dict(client, resolutions=[effect]))
        return verify(decision, before, after, require_playback=False, allow_options_boundary=True)

    assert outcome(receipt) == 'applied'
    for field, wrong_value in (('option_id', 99), ('owner', 8), ('source', 222), ('target', 8401)):
        altered = deepcopy(receipt)
        altered['submission'][field] = wrong_value
        assert outcome(altered) == 'pending'
    assert outcome(dict(receipt, entity_changes=[c for c in receipt['entity_changes'] if c[1] != 'ZONE'])) == 'applied'
    for tag in ('INTERACTABLE_OBJECT', 'NUM_RESOURCES_SPENT_THIS_GAME'):
        assert outcome(dict(receipt, entity_changes=[c for c in receipt['entity_changes'] if c[1] != tag])) == 'pending'
    assert outcome(dict(receipt, post_state=dict(receipt['post_state'], gold=7))) == 'pending'


def test_split_hero_title_uses_the_same_five_tribes(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    from legacy_client.live.vision import races_from_hero_banner

    title = [dict(text='选择', confidence=.99986, point=(.45273, .12391)),
             dict(text='一个英雄', confidence=.99989, point=(.52803, .12344))]
    subtitle = dict(text='畸变怪,野兽,野猪人,鱼人,龙', confidence=.95214, point=(.50195, .16953))
    assert races_from_hero_banner([subtitle, *reversed(title)]) == ['ABERRATION','BEAST','DRAGON','MURLOC','QUILBOAR']
    whole = dict(text='选择一个英雄', confidence=.999, point=(.50,.123))
    extra = dict(text='倒计时', confidence=.999, point=(.44,.106))
    assert races_from_hero_banner([subtitle, whole, extra]) == races_from_hero_banner([subtitle, whole])
    assert races_from_hero_banner(title[:1]+[subtitle]) is None
    assert races_from_hero_banner(title[:1]+[dict(title[1], point=(.52803,.14)),subtitle]) is None
    assert races_from_hero_banner(title+[dict(subtitle, text='畸变怪,野兽,野猪人,鱼人')]) is None


def test_discover_source_requires_a_witnessed_owned_player_enchantment(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'desktop'))
    monkeypatch.syspath_prepend(str(root/'tools/live_replay'))
    from legacy_client.live.legacy_protocol.power import Entity
    from legacy_client.live.projection import Projector

    spell = 'BG34_Treasure_606'
    enchantment = spell+'pe'
    tags = dict(CARDTYPE='ENCHANTMENT',CONTROLLER='6',ZONE='PLAY',ATTACHED='17',
                USE_DISCOVER_VISUALS='1',CREATOR='3045',CREATOR_DBID='127965')
    creator = Entity(3045,spell,tags=dict(CONTROLLER='6',ZONE='REMOVEDFROMGAME'))
    state = SimpleNamespace(players={6:17},entities={3045:creator,3225:Entity(3225,enchantment,tags=tags)})
    interaction = dict(mode='choice',choice_type='GENERAL',source_entity=3225,owner=6)
    data = dict(local_player_id=6,interaction=interaction)
    projector = Projector({}, {spell:dict(kind='tavern_spell',dbf=127965)})
    assert projector._pending_source(state,data) == spell
    for k,v in [('CONTROLLER','7'),('ATTACHED','18'),('CREATOR_DBID','120000'),('CREATOR','3225'),
                ('USE_DISCOVER_VISUALS','0'),('ZONE','SETASIDE')]:
        state.entities[3225]=Entity(3225,enchantment,tags={**tags,k:v})
        assert projector._pending_source(state,data) == enchantment
    state.entities[3225]=Entity(3225,enchantment,tags=tags)
    assert projector._pending_source(state,dict(data,interaction=dict(interaction,owner=7))) == enchantment
    assert projector._pending_source(state,dict(data,interaction=dict(interaction,source_entity=3045))) == spell


def test_archived_periodic_big_winner_offer_reaches_the_model():
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    match = root/'runs/live/client/artifacts/runs/20261203-230610-947009/match-0001'
    power = next((match/'session-archives').glob('*/raw/*/Power.log'), None)
    if power is None:
        pytest.skip('private client archive is not installed')
    # Native extensions are process-wide. Run this release exactly as the live client
    # starts it even if earlier simulator tests imported a different wheel.
    subprocess.run([sys.executable, '-c',
                    'from test_live_triple_receipt import replay_periodic_offer; '
                    'import sys; replay_periodic_offer(sys.argv[1])', str(power)],
                   cwd=Path(__file__).parent, check=True)


def replay_periodic_offer(archive):
    import sys

    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root/'desktop'), str(root/'tools/live_replay')]
    from legacy_client.live.actions import bind_actions
    from legacy_client.live.adaptive import AdaptiveProjector
    from legacy_client.live.logs import LogReader
    from legacy_client.live.policy import DesktopPolicy
    from live_session import LiveLog
    from release_deployment import OfficialDeployment, ReleasePolicy

    match = root/'runs/live/client/artifacts/runs/20261203-230610-947009/match-0001'
    power = Path(archive)
    deployment = OfficialDeployment.open()
    model = DesktopPolicy(ReleasePolicy(deployment.default_model(),deployment),deployment,LiveLog(match,deployment=deployment))
    reader = LogReader(match)
    reader.state.balanced_async_blocks = True
    anchor = power.stat().st_mtime
    with power.open(encoding='utf-8-sig') as stream:
        for line in stream:
            reader.feed(line.rstrip('\r\n'),anchor=anchor)
            if 'ChoiceCardMgr.WaitThenShowChoices() - id=12 BEGIN' in line:
                break
        else:
            pytest.fail('archived discover panel did not open')
    if not reader.state.build:
        reader.state.build='258741'
    reader.caught_up = True
    reader.public_observation = reader.state.observe(source_updated_at=reader.latest_time)
    lobby = json.loads((match/'lobby-observation.json').read_bytes())
    data = dict(reader.public_observation.to_dict(),game_id=lobby['game_id'])
    assert data['interaction']['request_id']==12 and data['interaction']['source_entity']==3225
    assert reader.state.entities[3225].card_id=='BG34_Treasure_606pe'
    assert '12' not in {str(request) for request in reader.choice_sends}
    projector = AdaptiveProjector(json.loads((root/'desktop/legacy_client/258741.json').read_bytes()),model.card_info)
    projector.observe_lobby(lobby['game_id'],lobby['races'])
    snapshot = projector.build_public(reader,data,now=reader.latest_time)
    snapshot['action_profile']=model.action_profile
    model.enrich_snapshot(snapshot,reader,data)
    assert snapshot['view']['pending_source']=='BG34_Treasure_606'
    assert snapshot['client']['interaction']['source_entity']==3225
    bindings = bind_actions(snapshot)
    assert {b.source for b in bindings} == {7748,7749,7750}
    decision = model.decide(snapshot,bindings)
    assert decision.binding.kind=='choose' and decision.binding.choice_id==12
    assert decision.binding.source in (7748,7749,7750)

    # An unfamiliar periodic enchantment must not make the known offers
    # unselectable. Preserve the raw source ID for diagnosis and use only a
    # neutral source feature. An unknown actual offer still fails encoding.
    from legacy_client.live.contracts import Blocked
    from legacy_client.live.lifecycle import server_single_request
    from legacy_client.live.legacy_protocol.power import Entity

    assert server_single_request(data)[1]==12
    assert reader.state.choice['turn']==data['turn']
    source=reader.state.entities[3225]
    unknown='BG_TEST_UNMAPPED_PERIODIC_EFFECT'
    reader.state.entities[3225]=Entity(3225,unknown,tags=source.tags)
    degraded=projector.build_public(reader,data,now=reader.latest_time)
    degraded['action_profile']=model.action_profile
    model.enrich_snapshot(degraded,reader,data)
    assert degraded['view']['pending_source'] is None
    assert degraded['approximation']['fields']['pending_source']['source_card_id']==unknown
    assert degraded['client']['interaction']['source_entity']==3225
    assert bind_actions(degraded)==bindings
    assert model.decide(degraded,bindings).binding in bindings

    missing_offer=dict(data,choices=[dict(data['choices'][0],card_id='BG_TEST_UNKNOWN_OFFER'),*data['choices'][1:]])
    blocked=projector.build_public(reader,missing_offer,now=reader.latest_time)
    assert blocked['view']['pending_source']==unknown
    with pytest.raises(Blocked,match='Unknown model card'):
        model.decide(blocked,bindings)


def test_freeze_can_settle_at_next_options_with_its_own_counter(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    from legacy_client.live.contracts import Binding
    from legacy_client.live.verification import verify

    decision = SimpleNamespace(binding=Binding(2,'freeze',source=30,option_id=4))
    old = dict(turn=8,mode='GT_BATTLEGROUNDS',local_player_id=2,log_position=100,
               controls=[dict(entity_id=30,controller=2,card_id='TB_BaconShopLockAll_Button')])
    before = dict(game_id='g',revision=1,client=old)
    receipt = dict(kind='freeze',block_type='PLAY',complete=False,closed_by='next_options',
                   source=30,started_at_log_position=102,log_position=108,
                   entity_changes=[(30,'TAG_SCRIPT_DATA_NUM_1','1','2')],
                   submission=dict(source=30,owner=2,target=0,sub_option_id=-1,option_id=4,log_position=101))

    def outcome(item):
        after = dict(before,revision=2,client=dict(old,log_position=110,resolutions=[item]))
        return verify(decision,before,after,allow_options_boundary=True)

    assert outcome(receipt) == 'applied'
    assert outcome(dict(receipt,entity_changes=[(31,'TAG_SCRIPT_DATA_NUM_1','1','2')])) == 'pending'
    assert outcome(dict(receipt,submission=dict(receipt['submission'],option_id=5))) == 'pending'


def test_archived_scrap_scraper_preview_keeps_its_target_and_transaction(monkeypatch, tmp_path):
    from dataclasses import replace

    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "desktop"))
    from live_session import RELEASE
    monkeypatch.syspath_prepend(str(RELEASE / "ocr-site"))
    pytest.importorskip("cv2")
    from legacy_client.live.contracts import Binding, Blocked, Decision
    from legacy_client.live.controller import Controller
    from legacy_client.live.frame_gate import FrameGate, pixel_motion
    from legacy_client.live.practical import PracticalGeometry
    from legacy_client.live.target_ui import stable_preview_pose, targeting_arrow
    from legacy_client.live.vision import crop_box

    path = root / "runs/live/client/artifacts/runs/20261203-011734-152252/match-0001"
    frames = (path / "visual-evidence/choice-wait-last.jpg",
              path / "incidents/20261203-013531-557516-003-stalled.png",
              path / "incidents/20261203-013140-073520-002-stalled.png")
    if not all(f.exists() for f in frames):
        pytest.skip("private release frames are not installed")
    captured = {}
    with gzip.open(path / "decisions-full.jsonl.gz") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('sequence') in (113, 114) and 'snapshot' in row:
                captured[row['sequence']] = row
                if len(captured) == 2:
                    break
    before, stage = [captured[i]['snapshot'] for i in (113, 114)]
    parent, child = [Decision(**{**captured[i]['decision'],
                                'binding': Binding(**captured[i]['decision']['binding'])}) for i in (113, 114)]
    profile = json.loads((root / "desktop/legacy_client/258741.json").read_bytes())
    geometry = PracticalGeometry(profile)
    with Image.open(frames[0]) as baseline, Image.open(frames[1]) as active, Image.open(frames[2]) as idle:
        assert targeting_arrow(baseline) and targeting_arrow(active) and not targeting_arrow(idle)
        measured = stable_preview_pose(baseline, active, stage, child.binding, geometry)
        assert measured is not None
        point, centers = measured
        x, y = point
        assert pixel_motion(baseline, active, crop_box([x - .04, y - .06, .08, .12], active.size)) > 10
        assert geometry.plan(child, stage)[0] == ('click', list(point))
        assert stable_preview_pose(idle, active, stage, child.binding, geometry) is None
        assert stable_preview_pose(baseline, active, stage, replace(child.binding, choice_id='different'), geometry) is None
        shop_entity = stage['client']['shop'][0]['entity_id']
        unauthorized = replace(child.binding, source=shop_entity, target=shop_entity)
        assert stable_preview_pose(baseline, active, stage, unauthorized, geometry) is None

        window=SimpleNamespace(token=lambda:'game-window',dpi=profile['dpi'],rect=(0,0,*profile['client_size']))
        direct=FrameGate(SimpleNamespace(window=lambda:window),profile)
        assert direct.supports_direct(stage,(parent,before,0),child.binding)
        direct_ready=direct.direct_admit(stage,(parent,before,0),child.binding)
        assert direct_ready['activation_target_hit']==point and direct.captures==0
        assert not direct.supports_direct(stage,(parent,before,0),replace(child.binding,choice_id='different'))

        gate = FrameGate(SimpleNamespace(), profile)
        gate.admitted_binding = child.binding
        stage['visual'].update(target_preview_hit=point, target_preview_centers=centers)
        gate._recheck_capture = lambda *args: (active, None)
        gate.recheck_interaction(stage, None)
        gate._recheck_capture = lambda *args: (idle, None)
        with pytest.raises(Blocked, match='target preview changed'):
            gate.recheck_interaction(stage, None)

    controller = Controller(SimpleNamespace(), None, SimpleNamespace(), tmp_path, practical=True, clock=lambda: 8.)
    controller.pending = (parent, before, 0.)
    raw = dict(game_id=before['game_id'], client=before['client'])
    assert not controller.unsent_reconciliation(raw)
    closed = dict(raw, visual=dict(local_targeting_arrow=False, observed_at=6.))
    opened = dict(raw, visual=dict(local_targeting_arrow=True, observed_at=6.5))
    assert not controller.unsent_reconciliation(closed)
    assert not controller.unsent_reconciliation(opened)
    closed['visual']['observed_at'] = 7.
    assert not controller.unsent_reconciliation(closed)
    closed['visual']['observed_at'] = 7.2
    assert controller.unsent_reconciliation(closed)


def test_uncertain_buy_expires_only_with_new_turn_and_new_authorized_shop(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tools/live_replay"))
    monkeypatch.syspath_prepend(str(root / "desktop"))
    from legacy_client.live.controller import Controller
    from legacy_client.live.contracts import Decision, Binding

    path = root / "runs/live/client/artifacts/runs/20261202-163335-406656/match-0001/decisions-full.jsonl.gz"
    if not path.exists():
        pytest.skip("private release match is not installed")
    pair = []
    with gzip.open(path) as lines:
        for line in lines:
            row = json.loads(line)
            snap = row.get("snapshot")
            if not snap or row["decision"]["binding"]["kind"] != "buy":
                continue
            if not pair or snap["client"]["turn"] > pair[0]["snapshot"]["client"]["turn"]:
                pair.append(row)
            if len(pair) == 2:
                break
    prior, next_row = pair
    d = Decision(**dict(prior["decision"],binding=Binding(**prior["decision"]["binding"])))
    policy = SimpleNamespace(action_profile="37.2-hsrl",peer_round=True)
    controller = Controller(policy,None,None,tmp_path,practical=True)
    controller.pending=(d,prior["snapshot"],0)
    current=next_row["snapshot"]
    current["recovery_options_position"]=current["client"]["log_position"]
    assert not controller.expire_unverified_purchase(prior["snapshot"])
    with monkeypatch.context() as patch:
        patch.setitem(current, "recovery_options_position", prior["snapshot"]["client"]["log_position"])
        assert not controller.expire_unverified_purchase(current)
    with monkeypatch.context() as patch:
        patch.setitem(current, "options", [])
        assert not controller.expire_unverified_purchase(current)
    assert controller.expire_unverified_purchase(current)
    assert controller.pending is None
    archive, = (tmp_path / "unverified-purchases").glob("*.json")
    assert json.loads(archive.read_bytes())["automatic_resend"] is False


def test_full_board_magnetic_drop_uses_verified_gap_for_rightmost_host(monkeypatch,tmp_path):
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/"desktop"))
    from legacy_client.live.practical import PracticalGeometry
    from legacy_client.live.contracts import Binding, Blocked, Decision
    from legacy_client.live.controller import Controller
    from dataclasses import replace
    geom=PracticalGeometry(json.loads((root/"desktop/legacy_client/258741.json").read_bytes()))
    data=dict(hand=[dict(entity_id=4575,position=1)],board=[
        dict(entity_id=i,position=p) for p,i in enumerate([1,2,3,4,5,3808,3811],1)],
        shop=[],choices=[],turn=7,local_player_id=5,log_position=250,client_submission_position=100)
    snap=dict(game_id='match',client=data,view=dict(pending=0))
    binding=Binding(132,'magnetize',source=4575,target=3811,position=6)
    decision=Decision('match',1,'stamp',132,binding,'model','logits')
    hits=[geom.plan(decision,snap)[0][2][0] for _ in range(6)]
    assert abs(hits[0]-.69593125)*2560 < 1
    assert hits==[hits[0]]*6
    controller=Controller(SimpleNamespace(),geom,SimpleNamespace(),tmp_path,practical=True,clock=lambda:5.)
    controller.pending=(decision,snap,0.)
    later={**snap,'client':{**data,'client_submission_position':251}}
    assert not controller.unsent_reconciliation(later)
    assert geom.plan(decision,snap)[0][2][0]==hits[0]
    assert controller.unsent_reconciliation(snap)
    following=geom.plan(decision,snap)[0][2][0]
    assert .6637<hits[0]<following<.7445
    assert geom.plan(decision,snap)[0][2][0]==following
    with pytest.raises(Blocked):geom.plan(replace(decision,binding=replace(binding,position=5)),snap)


def test_clunker_junker_binds_targeted_row_unknown_dual_play_is_auditable(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"tools/live_replay"))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"desktop"))
    from legacy_client.live.actions import bind_actions
    def card(eid,card_id):
        return dict(entity_id=eid,card_id=card_id,card_type="MINION",controller=8,position=1,tags={})
    data=dict(hand=[card(7395,"BG29_503")],board=[card(8101,"host")],shop=[],controls=[])
    rows=[dict(id=2,entity=7395,type="POWER",error="NONE",has_targets=True,targets=[8101]),
          dict(id=3,entity=7395,type="POWER",error="NONE",has_targets=False,targets=[])]
    snap=dict(client=data,view=dict(board=[]),action_profile="37.2-hsrl",options=rows)
    assert [(b.option_id,b.targets) for b in bind_actions(snap) if b.kind=="play"]==[(2,(8101,))]*2
    assert "binding_conflicts" not in snap
    data["hand"][0]["card_id"]="unknown"
    assert [b.kind for b in bind_actions(snap)]==["end"]
    assert set(snap["binding_conflicts"])=={46,47}
    for slot in snap["binding_conflicts"].values():
        assert [b["option_id"] for b in slot["server_bindings"]]==[2,3]


def test_magnetic_attachment_tags_must_name_same_enchantment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"desktop"))
    from legacy_client.live.verification import root_attaches_source_to_target
    tags=[(5000,"ATTACHED","","3811"),(5000,"CREATOR","","4575")]
    assert root_attaches_source_to_target(tags,4575,3811)
    assert not root_attaches_source_to_target(tags,4575,3808)
    assert not root_attaches_source_to_target([tags[0],(5001,*tags[1][1:])],4575,3811)


def test_hsrl_freeze_requires_fresh_turn_even_after_purchase(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"desktop"))
    from legacy_client.live.action_profiles import hsrl_can_freeze, shop_freeze_state
    def shop(*flags):
        return [dict(entity_id=i,tags=dict(FROZEN=str(flag))) for i,flag in enumerate(flags,1)]

    before=shop_freeze_state(shop(0,0))
    assert hsrl_can_freeze(shop(0,0),())
    assert not hsrl_can_freeze(shop(1,1),json.loads(json.dumps(before)))
    assert hsrl_can_freeze(shop(1),before)
    assert hsrl_can_freeze(shop(1,1),shop_freeze_state(shop(0,1)))
    assert hsrl_can_freeze(shop(1,1),())
    assert not hsrl_can_freeze([],())

    from legacy_client.live.contracts import Binding, Decision
    from legacy_client.live.controller import Controller
    profile=SimpleNamespace(action_profile="37.2-hsrl",peer_round=True)
    controller=Controller(profile,None,None,tmp_path,practical=True)
    def snapshot(flags):
        return dict(game_id="game",client=dict(turn=12,log_position=10,shop=shop(*flags)))
    bindings=(Binding(0,"end"),Binding(2,"freeze"))
    decision=Decision("game",1,"original",2,bindings[1],"model","logits")
    assert controller._guarded_bindings(snapshot([0,0]),bindings)==bindings
    manual=snapshot([0,0])
    manual['client']['freeze_submitted_this_turn']=True
    assert controller._guarded_bindings(manual,bindings)==bindings[:1]
    controller._charge_receipt(("game",12),decision,snapshot([0,0]))
    assert controller._guarded_bindings(snapshot([1,1]),bindings)==bindings[:1]
    purchase=Decision("game",2,"purchase",8,Binding(8,"buy"),"model","logits")
    controller._charge_receipt(("game",12),purchase,snapshot([1,1]))
    assert controller._guarded_bindings(snapshot([1,1]),bindings)==bindings[:1]
    next_turn=snapshot([1,1])
    next_turn['client']['turn']=13
    assert controller._guarded_bindings(next_turn,bindings)==bindings


def test_power_exhausted_after_options_waits_for_new_server_rows(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"desktop"))
    from legacy_client.live.legacy_protocol.power import PowerState
    state=PowerState(8)
    power=state.entity(105)
    power.tags.update(CONTROLLER="8",CARDTYPE="HERO_POWER",EXHAUSTED="0")
    def feed(method,body):
        state.feed("D 10:00:00.0000000 GameState."+method+"() - "+body)
    feed("DebugPrintOptions","id=33")
    feed("DebugPrintOptions","option 1 type=POWER mainEntity=105 error=NONE errorParam=")
    assert state.options[0]["entity"]==105
    feed("DebugPrintPower","TAG_CHANGE Entity=105 tag=EXHAUSTED value=1")
    assert state.options_pending and not state.options
    feed("DebugPrintOptions","id=34")
    feed("DebugPrintOptions","option 19 type=POWER mainEntity=105 error=REQ_NOT_EXHAUSTED_HERO_POWER errorParam=")
    assert not state.options_pending and state.options[0]["error"]=="REQ_NOT_EXHAUSTED_HERO_POWER"


def test_stacked_magnetic_proof_binds_to_played_card_and_existing_host(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"desktop"))
    from legacy_client.live.acceptance import magnetic_target_matches
    sub=dict(source=6164,owner=4,option_id=1,log_position=128423)
    root=SimpleNamespace(source=6164,submission=sub,log_position=128498,target=None,
                         stacked_magnetic_attachment=(5306,5304),entity_changes=())
    event=dict(source=6164,target=5304,option_id=1)
    assert magnetic_target_matches(root,event,4)
    for change in (dict(source=5306),dict(target=5306),dict(option_id=2)):
        assert not magnetic_target_matches(root,{**event,**change},4)
    assert not magnetic_target_matches(root,event,8)
    root.submission={**sub,"source":7111}
    assert not magnetic_target_matches(root,event,4)


def test_desktop_direct_play_uses_no_capture_and_keeps_the_press_authorization(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import Binding, Blocked
    from legacy_client.live.pipeline import LivePipeline

    profile=dict(client_size=[2560,1600],dpi=96)
    window=SimpleNamespace(rect=(0,0,2560,1600),dpi=96,token=lambda:'game-window')
    def forbidden_capture():
        pytest.fail('ordinary play must not capture a frame')
    backend=SimpleNamespace(window=lambda:window,capture=forbidden_capture)
    reader=SimpleNamespace(poll=lambda:client,live_tail_current=lambda:True,state=SimpleNamespace(options_position=9))
    pipeline=LivePipeline(reader,SimpleNamespace(lobby_races=['BEAST']),backend,profile,
                          SimpleNamespace(direct_dispatch=True),lambda:None,tmp_path)
    client=dict(game_id='g',turn=4,phase='recruit',local_player_id=1,
                hand=[dict(entity_id=11,position=1,card_id='SPELL',card_type='SPELL')],
                shop=[],board=[],choices=[])
    state=dict(game_id='g',revision=1,client=client,view=dict(pending=0),approximation={'fields':{}})
    pipeline.project=lambda data:{**state,'client':data}
    monkeypatch.setattr('legacy_client.live.pipeline.state_stamp',lambda snapshot:'same')
    monkeypatch.setattr('legacy_client.live.pipeline.execution_stamp',
                        lambda snapshot:tuple(c['entity_id'] for c in snapshot['client']['hand']))
    binding=Binding(46,'play',source=11,option_id=2)
    candidate,_=pipeline.prepare(client)
    admitted=pipeline.check_action(candidate,binding)
    assert admitted['visual']['direct_dispatch']
    pipeline.pre_press(admitted)
    assert pipeline.gate.captures==0

    client={**client,'client_submission_position':10}
    with pytest.raises(Blocked,match='submission arrived'):
        pipeline.pre_press(admitted)
    with pytest.raises(Blocked,match='authorization after'):
        pipeline.check_action({**candidate,'client':client},binding)
    client={**client,'client_submission_position':None}
    reader.live_tail_current=lambda:False
    with pytest.raises(Blocked,match='Power log'):
        pipeline.pre_press(admitted)
    reader.live_tail_current=lambda:True
    client={**client,'hand':[dict(client['hand'][0],entity_id=12)]}
    with pytest.raises(Blocked,match='state changed'):
        pipeline.pre_press(admitted)


def test_opening_deal_grace_only_after_a_moving_first_shop(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live import pipeline
    from legacy_client.live.contracts import Binding, Blocked

    clock=[10.]
    monkeypatch.setattr(pipeline,'time',SimpleNamespace(monotonic=lambda:clock[0]))
    pipe=pipeline.LivePipeline(None,None,None,{},SimpleNamespace(direct_dispatch=True),lambda:None,tmp_path)
    buy=Binding(8,'buy',source=11,option_id=1)
    card=dict(entity_id=11,position=1,card_id='MINION')
    ready=dict(game_id='g',client=dict(turn=1,shop=[card],board=[],hand=[]))
    moving=dict(ready,playback_task_list=5,playback_objects={'shop':{'ready':False}})
    def block():
        with pytest.raises(Blocked,match='tavern playback'):
            pipe.check_direct_authorization(moving,moving,buy)

    pipe.check_direct_authorization(ready,ready,buy)
    block()
    clock[0]+=1.
    block()
    for age in (.02,.30):
        clock[0]=11.+age
        with pytest.raises(Blocked,match='opening shop'):
            pipe.check_direct_authorization(ready,ready,buy)
    clock[0]=11.36
    pipe.check_direct_authorization(ready,ready,buy)
    block()
    other=dict(ready,game_id='other')
    pipe.check_direct_authorization(other,other,buy)
    block()
    pipe.last_pressed_layout=pipe.pressed_layout(ready)
    pipe.check_direct_authorization(ready,ready,buy)


def test_playback_allows_unaffected_shop_but_waits_for_a_different_shop(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import Binding, Blocked
    from legacy_client.live.pipeline import LivePipeline, require_playback_objects

    pipeline=LivePipeline(None,None,None,{},SimpleNamespace(direct_dispatch=True),lambda:None,tmp_path)
    def card(eid,slot):
        return dict(entity_id=eid,position=slot,card_id='MINION')
    state=dict(game_id='g',client=dict(turn=5,shop=[card(11,1)],board=[],hand=[card(12,1)]))
    pipeline.last_pressed_layout=pipeline.pressed_layout(state)
    state['client']['hand'].append(card(13,2))
    state['playback_objects']=dict(shop={'ready':True},hand={'ready':False})
    buy=Binding(8,'buy',source=11,option_id=1)
    require_playback_objects(state,buy,direct=True)
    pipeline.check_playback_layout(state,buy)
    state['client']['shop']=[card(14,1)]
    with pytest.raises(Blocked,match='slots changed'):
        pipeline.check_playback_layout(state,buy)

    # The T7 consume animation still occupied the old slots after the entity
    # list converged. A fresh decision on the same row must also wait.
    state['playback_task_list']=2599
    moving={**state,'playback_objects':{'shop':{'ready':False}}}
    with pytest.raises(Blocked,match='tavern playback'):
        pipeline.check_direct_authorization(moving,state,buy)
    with pytest.raises(Blocked,match='tavern playback'):
        pipeline.check_direct_authorization(state,state,buy)
    settled={k:v for k,v in state.items() if k not in ('playback_task_list','playback_objects')}
    pipeline.check_direct_authorization(state,settled,buy)

    sell=Binding(16,'sell',source=25,option_id=3)
    board={**state,'client':{**state['client'],'board':[card(25,1),card(26,2)]},
           'playback_objects':{'board':dict(ready=True)}}
    shifted={**board,'playback_objects':{'board':dict(ready=False,observed=[(25,2,'MINION'),(26,1,'MINION')],
                                                      expected=[(25,1,'MINION'),(26,2,'MINION')])}}
    with pytest.raises(Blocked,match='moving board slots'):
        pipeline.check_direct_authorization(shifted,board,sell)
    pipeline.check_direct_authorization(shifted,board,Binding(2,'freeze',source=42,option_id=4))


def test_fixed_freeze_and_choose_one_minion_use_direct_root_only(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import Binding
    from legacy_client.live.frame_gate import FrameGate
    from legacy_client.live.pipeline import direct_layout_zones

    gate=FrameGate(SimpleNamespace(),{})
    state=dict(view=dict(pending=0),client=dict(phase='recruit',hand=[dict(entity_id=17,card_type='MINION')],board=[]))
    freeze=Binding(2,'freeze',source=40,option_id=1)
    play=Binding(46,'play',source=17,position=0,option_id=2,branches=((18,0,'NONE',()),(19,1,'NONE',())))
    assert gate.supports_direct(state,None,freeze) and direct_layout_zones(state,freeze)==()
    assert gate.supports_direct(state,None,play) and direct_layout_zones(state,play)==('hand','board')
    branch=Binding(30,'branch',source=18,sub_option_id=0)
    assert not gate.supports_direct({**state,'view':{'pending':3}},None,branch)


def test_wrong_buy_requires_its_own_completed_receipt_and_new_options(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import Binding,Decision
    from legacy_client.live.controller import Controller

    ctrl=Controller(SimpleNamespace(direct_dispatch=True),None,None,tmp_path,practical=True,clock=lambda:1.)
    d=Decision('g',1,'p',8,Binding(8,'buy',source=20,option_id=4),'test','a','b')
    old=dict(game_id='g',client=dict(turn=7,local_player_id=5,log_position=50,shop=[{'entity_id':20},{'entity_id':21}]),
             options=[dict(id=3,entity=40,error='NONE',targets=[21])])
    send=dict(owner=5,source=40,option_id=3,log_position=51,target=21)
    new=dict(game_id='g',client=dict(turn=7,local_player_id=5,phase='recruit',ready=True,client_submission_position=51),
             recovery_submissions=[send],recovery_options_position=50)
    ctrl.pending=(d,old,0.)
    assert ctrl.reconcile_wrong_purchase(d,old,new,0.)=='waiting_receipt'
    receipt=dict(source=21,kind='buy',complete=True,submission=send,log_position=54,zone_transitions=[[21,'PLAY','HAND']])
    new['client']['resolutions']=[receipt]
    assert ctrl.reconcile_wrong_purchase(d,old,new,0.)=='waiting_receipt'
    new['recovery_options_position']=55
    assert ctrl.reconcile_wrong_purchase(d,old,{**new,'game_id':'other'},0.) is None
    assert ctrl.reconcile_wrong_purchase(d,old,new,0.)=='reconciled_wrong_purchase'
    assert ctrl.pending is None and ctrl.reconcile_wrong_purchase(d,old,new,0.) is None
    record=json.loads(next((tmp_path/'wrong-purchases').glob('*.json')).read_bytes())
    assert record['actual']==21 and not record['intended_action_applied']


def test_direct_recruit_grace_and_fast_new_hand_admission(monkeypatch, tmp_path):
    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    from legacy_client.live.contracts import Binding, Blocked
    from legacy_client.live.pipeline import LivePipeline

    profile = json.loads((root/'desktop/legacy_client/258741.json').read_bytes())
    window = SimpleNamespace(rect=(0,0,2560,1600),dpi=profile['dpi'],token=lambda:'game-window')
    blank = Image.new('RGB', (2560,1600), (50,40,35))
    visible = blank.copy()
    # High-contrast printing at grip 1, a smooth hand tray at grip 2.
    for y in range(1512, 1566, 4):
        visible.paste((220,210,180),(1092,y,1139,y+2))
    frame = blank
    backend = SimpleNamespace(window=lambda:window, capture=lambda:(frame,window))
    now = [10.]
    monkeypatch.setattr('legacy_client.live.pipeline.time.monotonic', lambda:now[0])
    reader = SimpleNamespace(poll=lambda:client, live_tail_current=lambda:True, state=SimpleNamespace(options_position=9))
    pipeline = LivePipeline(reader,SimpleNamespace(lobby_races=['BEAST']),backend,profile,
                            SimpleNamespace(direct_dispatch=True),lambda:None,tmp_path)
    client = dict(game_id='g',turn=1,phase='recruit',local_player_id=1,hand=[],shop=[],board=[],choices=[])
    pipeline.project = lambda data:dict(game_id='g',revision=1,client=data,view=dict(pending=0),approximation={'fields':{}})
    monkeypatch.setattr('legacy_client.live.pipeline.state_stamp',lambda _: 'same')
    monkeypatch.setattr('legacy_client.live.pipeline.execution_stamp',
                        lambda s:(s['client']['turn'],tuple(c['entity_id'] for c in s['client']['hand'])))
    refresh = Binding(2,'refresh',source=3,option_id=1)
    candidate,_ = pipeline.prepare(client)
    with pytest.raises(Blocked,match='first recruit action'):
        pipeline.check_action(candidate,refresh)
    now[0] += pipeline.FIRST_RECRUIT_BUTTON_GRACE / 2
    with pytest.raises(Blocked,match='first recruit action'):
        pipeline.check_action(candidate,refresh)
    now[0] += pipeline.FIRST_RECRUIT_BUTTON_GRACE / 2 + .001
    pipeline.check_action(candidate,refresh)
    pipeline.check_action(candidate,refresh)
    assert pipeline.gate.captures == 0

    def card(entity, position):
        return dict(entity_id=entity,position=position,card_id='EBG_Spell_014',card_type='SPELL')

    client = dict(client,hand=[card(11,1),card(12,2)])
    candidate,_ = pipeline.prepare(client)
    first = Binding(46,'play',source=11,option_id=2)
    second = Binding(53,'play',source=12,option_id=3)
    with pytest.raises(Blocked,match='new hand card at its drag slot'):
        pipeline.check_action(candidate,first)
    frame = visible
    admitted = pipeline.check_action(candidate,first)
    assert admitted['visual']['direct_dispatch'] and pipeline.gate.captures == 2
    assert admitted['visual']['new_hand_slot_visible'] == 11
    pipeline.pre_press(admitted)
    pipeline.check_action(candidate,first)
    assert pipeline.gate.captures == 2
    with pytest.raises(Blocked,match='new hand card at its drag slot'):
        pipeline.check_action(candidate,second)
    now[0] += 1.3
    pipeline.check_action(candidate,second)
    assert pipeline.gate.captures == 3

    client = dict(client,turn=2)
    candidate,_ = pipeline.prepare(client)
    with pytest.raises(Blocked,match='first recruit action'):
        pipeline.check_action(candidate,refresh)


def test_sparse_new_hand_probe_on_archived_visible_and_empty_slots(monkeypatch):
    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'desktop'))
    from legacy_client.live.hand_hover import visible_hand_grip

    frames = root/'runs/live/client/artifacts/runs/20261203-214238-509130/match-0001/visual-evidence'
    empty, dealt = [frames/f'choice-wait-{n}.jpg' for n in (2,5)]
    if not empty.is_file() or not dealt.is_file():
        pytest.skip('private client frames are not installed')
    with Image.open(empty) as tray, Image.open(dealt) as cards:
        for x in (1035,1225,1425):
            point=(x/2560,1540/1600)
            assert not visible_hand_grip(tray,point)
            assert visible_hand_grip(cards,point)


def test_refresh_settle_targets_only_the_fresh_shop(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'desktop'))
    from legacy_client.live.contracts import Binding, Blocked
    from legacy_client.live.pipeline import LivePipeline

    pipeline=LivePipeline(None,None,None,{},SimpleNamespace(direct_dispatch=True),lambda:None,tmp_path)
    now=[10.]
    monkeypatch.setattr('legacy_client.live.pipeline.time.monotonic',lambda:now[0])
    snapshot=dict(game_id='g',client=dict(turn=8,phase='recruit'),view=dict(pending=0))
    refresh=Binding(2,'refresh',source=3)
    buy=Binding(8,'buy',source=30)
    play=Binding(46,'play',source=4)
    pipeline.check_recruit_timing(snapshot,refresh)
    pipeline.note_refresh_receipt(snapshot)
    now[0]+= .20
    for binding in (refresh,buy):
        with pytest.raises(Blocked,match='refreshed tavern'):
            pipeline.check_recruit_timing(snapshot,binding)
    pipeline.check_recruit_timing(snapshot,play)
    pipeline.check_recruit_timing(dict(snapshot,game_id='next-game'),buy)
    pipeline.check_recruit_timing(dict(snapshot,client=dict(turn=9,phase='recruit')),buy)
    now[0]+= .47
    pipeline.check_recruit_timing(snapshot,refresh)
    with pytest.raises(Blocked,match='refreshed tavern'):
        pipeline.check_recruit_timing(snapshot,buy)
    now[0]+= .06
    pipeline.check_recruit_timing(snapshot,buy)


def test_direct_retry_retires_only_complete_unchanged_no_submit_and_rejects_wrong_buy(monkeypatch,tmp_path):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import Binding, Decision
    from legacy_client.live.controller import Controller

    now=[0.0]
    controller=Controller(SimpleNamespace(direct_dispatch=True),None,object(),tmp_path,
                          practical=True,clock=lambda:now[0])
    buy=Binding(8,'buy',source=11,option_id=2)
    monkeypatch.setattr('legacy_client.live.controller.bind_actions',lambda s:(buy,))
    monkeypatch.setattr('legacy_client.live.controller.execution_stamp',
                        lambda s:tuple(card['entity_id'] for card in s['client']['shop']))
    client=dict(game_id='g',turn=4,phase='recruit',local_player_id=1,gold=5,ready=True,
                log_position=100,client_submission_position=98,shop=[dict(entity_id=11,position=1)])
    prior=dict(game_id='g',client=client)
    decision=Decision('g',1,'s',8,buy,'weights','scores')
    controller.pending=(decision,prior,0)
    controller.direct_released=0
    next_client=dict(client,log_position=103)
    current=dict(prior,client=next_client)
    now[0]=.41
    assert not controller.recover_direct_miss(current)
    now[0]=.50
    # Any fresh submission blocks retry, even without a server receipt.
    submitted=dict(current,client=dict(next_client,client_submission_position=102),
                   recovery_submission=dict(log_position=102,owner=1,target=12,option_id=2))
    assert controller.wrong_direct_submission(decision,prior,submitted)
    assert not controller.recover_direct_miss(submitted)
    assert controller.pending
    assert not controller.recover_direct_miss(current)
    now[0]=.60
    assert controller.recover_direct_miss(current)
    assert controller.pending is None
    assert controller.action_retries[controller.direct_action_key(buy,prior)] == now[0] + .20


def test_first_local_submission_is_not_replaced_by_the_next_action(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import Binding, Decision
    from legacy_client.live.controller import Controller

    controller=Controller(SimpleNamespace(direct_dispatch=True),None,object(),tmp_path,practical=True)
    controller.direct_released=0
    binding=Binding(8,'buy',source=11,option_id=2)
    decision=Decision('g',1,'s',8,binding,'weights','scores')
    before=dict(client=dict(local_player_id=1,log_position=100))
    correct=dict(log_position=101,owner=1,target=11,option_id=2)
    unrelated=dict(log_position=109,owner=1,target=12,option_id=3)
    after=dict(client=dict(client_submission_position=109),recovery_submission=unrelated,
               recovery_submissions=[correct,unrelated])
    assert not controller.wrong_direct_submission(decision,before,after)
    after['recovery_submissions'][0]=dict(correct,target=12)
    assert controller.wrong_direct_submission(decision,before,after)


def single_choice_client(request=12, **kwargs):
    cards=[dict(entity_id=i,position=n,card_id=f'BG_{i}',card_type='MINION',tags={})
           for n,i in enumerate((70,71,72),1)]
    actions=[dict(kind='choose',source=c['entity_id'],choice_id=request,evidence='server_choices') for c in cards]
    return dict(dict(game_id='g',mode='GT_BATTLEGROUNDS',turn=12,phase='choice',local_player_id=2,
                     gold=4,ready=True,options_pending=True,client_task_list=17,log_position=180,
                     client_submission_position=140,choices=cards,actions=actions,
                     interaction=dict(mode='choice',request_id=request,owner=2,source_entity=65,
                                      min_select=1,max_select=1,choice_type='GENERAL',protocol='server_single')),
                **kwargs)


def test_discover_retry_waits_for_request_proof_and_keeps_all_model_options(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import Binding, Decision
    from legacy_client.live.controller import Controller

    now=[0.]
    bindings=tuple(Binding(30+i,'choose',source=70+i,choice_id=12) for i in range(3))
    chosen=bindings[1]
    decision=Decision('g',1,'s',chosen.action,chosen,'weights','scores')
    def decide(_,offered):
        assert offered==bindings
        return decision
    policy=SimpleNamespace(direct_dispatch=True,decide=decide)
    controller=Controller(policy,SimpleNamespace(plan=lambda *_:[]),object(),tmp_path,
                          practical=True,clock=lambda:now[0])
    monkeypatch.setattr('legacy_client.live.controller.bind_actions',lambda s:bindings)

    # A loaded exact panel can authorize a click while ordinary Options are
    # suspended. The raw log must prove it did not leave the client.
    old=single_choice_client(options_pending=False,client_task_list=None,client_submission_position=None)
    before=dict(game_id='g',client=old)
    raw=single_choice_client(log_position=188,client_submission_position=None)
    after=dict(before,client=raw)
    for attempt in range(1,4):
        controller.pending=(decision,before,now[0]);controller.direct_released=now[0]
        now[0]+=.41
        assert controller.direct_miss_candidate(raw)
        guarded=(dict(raw,choice_sends={'12':(71,182)}),
                 dict(raw,client_submission_position=182),
                 dict(raw,actions=raw['actions'][:2]),
                 dict(raw,interaction=dict(raw['interaction'],display_state='waiting')),
                 dict(raw,local_player_id=3),
                 dict(raw,choices=raw['choices'][::-1]),
                 dict(raw,resolutions=[dict(block_type='CHOICE:12',log_position=183)]),
                 single_choice_client(13,log_position=188,client_submission_position=None))
        assert not any(controller.direct_miss_candidate(state) for state in guarded)
        assert not controller.recover_direct_miss(after)
        now[0]+=.09
        assert controller.recover_direct_miss(after)
        assert controller.pending is None
        assert controller.tick(before)=='waiting_for_action_retry'
        if attempt==3:
            assert controller.tick(dict(before,client=single_choice_client(13)))=='dry_run'
        now[0]+=.19
        assert controller.tick(before)=='waiting_for_action_retry'
        now[0]+=.02
        assert controller.tick(before)=='dry_run'


def test_unsubmitted_market_choice_requires_same_offers_quotes_balance_and_no_debit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import Binding
    from legacy_client.live.controller import Controller

    old=single_choice_client(timewarp_menu=True)
    for c in old['choices']:c['tags']={'BACON_TIMEWARPED':'1','COST':'2'}
    raw=dict(old,log_position=186)
    raw.pop('timewarp_menu')  # Market classification is added by the policy.
    binding=Binding(30,'choose',source=70,choice_id=12)
    assert Controller.choice_no_submission(raw,old,binding)
    assert not Controller.choice_no_submission(dict(raw,gold=2),old,binding)
    assert not Controller.choice_no_submission(dict(raw,market_debits={'12':(70,2,183,185)}),old,binding)
    modified=[dict(c,tags=dict(c['tags'],COST='1')) for c in raw['choices']]
    assert not Controller.choice_no_submission(dict(raw,choices=modified),old,binding)


def test_unknown_input_can_expire_only_at_a_proven_new_recruit(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import Binding, Decision
    from legacy_client.live.controller import Controller

    now=[5.]
    controller=Controller(SimpleNamespace(direct_dispatch=True),None,object(),tmp_path,practical=True,
                          clock=lambda:now[0],recovery_timeout=120.)
    binding=Binding(8,'activate',source=31,option_id=7)
    decision=Decision('g',1,'s',8,binding,'weights','scores')
    state=dict(turn=11,phase='recruit',mode='GT_BATTLEGROUNDS',local_player_id=2,ready=True,log_position=100)
    before=dict(game_id='g',revision=1,client=state)
    controller.pending=(decision,before,0.)
    after=dict(game_id='g',revision=2,recovery_options_position=180,recovery_options_turn=11,
               client=dict(state,log_position=200,client_submission_position=102))
    assert controller.poll_pending(after,live_tail_current=lambda:True) == 'waiting_receipt'

    after['client']['turn']=12
    now[0]=125.
    assert controller.poll_pending(after,live_tail_current=lambda:True) == 'waiting_receipt_overdue_no_resend'
    after['recovery_options_turn']=12
    after['client']['interaction']=dict(request_id=17)
    assert controller.poll_pending(after,live_tail_current=lambda:True) == 'waiting_receipt_overdue_no_resend'
    after['client']['interaction']=None
    # A parsed observation by itself never suffices for retirement.
    now[0]=245.
    assert controller.poll_pending(after,live_tail_current=lambda:False) == 'waiting_receipt_overdue_no_resend'
    assert controller.pending is not None
    assert not list(tmp_path.glob('expired-turn-inputs/*.json'))
    assert controller.poll_pending(after,live_tail_current=lambda:True) == 'expired_closed_turn_input'
    assert controller.pending is None and controller.halted is None
    archive, = tmp_path.glob('expired-turn-inputs/*.json')
    record=json.loads(archive.read_bytes())
    assert record['outcome']=='prior_turn_result_unverified' and not record['automatic_resend']


def test_next_turn_discovery_can_replace_stale_transaction_only_with_its_own_header(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import Binding, Decision
    from legacy_client.live.controller import Controller
    from legacy_client.live.logs import RawState
    from legacy_client.live.legacy_protocol.power import Entity

    state=RawState()
    state.players[2]=6
    state.entities[6]=Entity(6,'',tags={'TURN':'12'})
    state.power_lines=178
    state._choices('id=12 PlayerId=2 ChoiceType=GENERAL CountMin=1 CountMax=1')
    state.entities[6].tags['TURN']='13'
    state._choices('Source=65')
    assert state.choice['turn']==12 and state.choice['log_position']==178

    controller=Controller(SimpleNamespace(direct_dispatch=True),None,object(),tmp_path,
                          practical=True,clock=lambda:20.)
    binding=Binding(8,'activate',source=31,option_id=7)
    before=dict(game_id='g',revision=1,client=dict(game_id='g',turn=11,phase='recruit',
                mode='GT_BATTLEGROUNDS',local_player_id=2,ready=True,log_position=100))
    controller.pending=(Decision('g',1,'s',8,binding,'weights','scores'),before,0.)
    assert controller.pending
    after=dict(game_id='g',revision=2,client=single_choice_client(),recovery_choice=state.choice)
    for bad in (dict(state.choice,turn=11),dict(state.choice,id=13),dict(state.choice,owner=3),
                dict(state.choice,log_position=99)):
        assert controller.poll_pending(dict(after,recovery_choice=bad),live_tail_current=lambda:True)=='waiting_receipt_overdue_no_resend'
    sent=dict(after,client=dict(after['client'],choice_sends={'12':(70,179)}))
    assert controller.poll_pending(sent,live_tail_current=lambda:True)=='waiting_receipt_overdue_no_resend'
    assert controller.poll_pending(after,live_tail_current=lambda:False)=='waiting_receipt_overdue_no_resend'
    assert controller.poll_pending(after,live_tail_current=lambda:True)=='expired_closed_turn_input'
    assert controller.pending is None
    record=json.loads(next(tmp_path.glob('expired-turn-inputs/*.json')).read_bytes())
    assert record['proof']['kind']=='new_turn_server_choice'
    assert record['proof']['request_id']==12 and not record['automatic_resend']


def test_unresolved_choice_captures_request_and_wrong_submission_stops_batch(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.incident_capture import IncidentCapture
    from legacy_client.live.supervisor import classify_run_end

    capture=IncidentCapture(tmp_path,None)
    controller=SimpleNamespace(pending=None,halted=None)
    data=single_choice_client()
    incident=capture.observe('choice_unsent_attempts_exhausted',data,controller)
    record=json.loads(incident.read_bytes())
    assert record['request']['id']==12
    assert [c['entity_id'] for c in record['request']['candidates']]==[70,71,72]
    assert capture.observe('choice_unsent_attempts_exhausted',data,controller) is None
    assert capture.observe('choice_unsent_attempts_exhausted',single_choice_client(13),controller)
    mismatch=classify_run_end(tmp_path,1,reason='observed client submission differs from the model-selected entity')
    assert mismatch['severity']=='S0' and mismatch['action']=='stop_batch'


def test_direct_discovery_clicks_one_measured_frame_and_rejects_entrance_only(monkeypatch):
    from PIL import Image
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'desktop'))
    from live_session import RELEASE
    monkeypatch.syspath_prepend(str(RELEASE/'ocr-site'))
    pytest.importorskip('cv2')
    from legacy_client.live.contracts import Binding, Blocked
    from legacy_client.live.frame_gate import FrameGate

    folder=root/'runs/live/client/artifacts/runs/20261203-084904-570710/match-0001/visual-evidence'
    baseline=folder/'choice-wait-2.jpg'
    ready=folder/'04.jpg'
    if not baseline.is_file() or not ready.is_file():
        pytest.skip('private discovery frames are not installed')
    data=json.loads(baseline.with_suffix('.json').read_bytes())['client']
    profile=json.loads((root/'desktop/legacy_client/258741.json').read_bytes())
    window=SimpleNamespace(token=lambda:'game-window',dpi=profile['dpi'])
    snapshot=dict(game_id=data['game_id'],client=data,view={'pending':5},visual={'window_token':'game-window'})
    binding=Binding(32,'choose',source=data['choices'][2]['entity_id'],
                    choice_id=data['interaction']['request_id'])
    with Image.open(baseline) as effects, Image.open(ready) as visible:
        backend=SimpleNamespace(capture=lambda:(effects,window))
        gate=FrameGate(backend,profile)
        assert gate.supports_direct(snapshot,None,binding)
        with pytest.raises(Blocked,match='visible model-selected discovery'):
            gate.direct_admit(snapshot,None,binding)
        backend.capture=lambda:(visible,window)
        before=gate.captures
        admitted=gate.direct_admit(snapshot,None,binding)
        assert admitted['direct_dispatch'] and gate.captures-before==1
        index=admitted['choice_ui']['entities'].index(binding.source)
        assert index==2
        assert admitted['discover_direct_hit'][0]>.65



def test_direct_target_retries_the_same_selection_only_without_a_submission(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'desktop'))
    from legacy_client.live.contracts import Binding, Decision
    from legacy_client.live.controller import Controller

    target=Binding(30,'target',source=21,target=21,choice_id='target:stamp')
    selected=Decision('g',1,'after',30,target,'weights','scores')
    client=dict(game_id='g',turn=8,phase='recruit',local_player_id=1,gold=5,ready=True,
                log_position=100,client_submission_position=98)
    original=dict(game_id='g',client=client,visual={'aimed_at':21})
    now=[.6]
    controller=Controller(SimpleNamespace(direct_dispatch=True),SimpleNamespace(plan=lambda d,s:[d.binding.target]),
                          None,tmp_path,practical=True,clock=lambda:now[0])
    controller.direct_target=(selected,original,0)
    monkeypatch.setattr('legacy_client.live.controller.bind_actions',lambda s:(target,))
    monkeypatch.setattr('legacy_client.live.controller.execution_stamp',lambda s:s['visual']['aimed_at'])
    controller._fresh=lambda snapshot,guard,binding:snapshot
    clicks=[]
    controller._execute=lambda plan,snapshot,**kwargs:clicks.extend(plan)
    complete=SimpleNamespace(tail_current=lambda:True)

    late={**original,'client':dict(client,log_position=103,client_submission_position=102)}
    parent=(selected,original,0)
    assert not controller.retry_direct_target(late,complete,parent,None)
    wrong={**original,'visual':{'aimed_at':22}}
    assert not controller.retry_direct_target(wrong,complete,parent,None)
    assert controller.retry_direct_target(original,complete,parent,None)
    assert not controller.retry_direct_target(original,complete,parent,None)
    assert clicks==[21]
    now[0]+=.19
    assert not controller.retry_direct_target(original,complete,parent,None)
    now[0]+=.02
    assert not controller.retry_direct_target(late,complete,parent,None)
    assert controller.retry_direct_target(original,complete,parent,None)
    assert clicks==[21,21]


def test_t10_other_hand_play_waits_for_actual_server_resolution(monkeypatch,tmp_path):
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'desktop'))
    monkeypatch.syspath_prepend(str(root/'tools/live_replay'))
    from legacy_client.live.contracts import Binding, Decision
    from legacy_client.live.controller import Controller
    from legacy_client.live.logs import LogReader

    path=root/'runs/live/client/artifacts/runs/20261207-164148-480675/match-0001'
    logs=list((path/'session-archives').glob('*/raw/*/Power.log'))
    if not logs:pytest.skip('private 13030 live match is not installed')
    ledger=json.loads((path/'unresolved-input.json').read_bytes())
    raw=dict(ledger['decision'])
    binding=dict(raw.pop('binding'))
    binding.update(targets=tuple(binding['targets']),branches=tuple(binding['branches']))
    decision=Decision(binding=Binding(**binding),**raw)
    before=ledger['before']
    # Replay an unaccepted drag + target with identical public options. An
    # open arrow or an unobserved frame must keep the source gesture pending.
    clock=[.6]
    retry=Controller(SimpleNamespace(direct_dispatch=True),None,None,tmp_path/'retry',
                     practical=True,clock=lambda:clock[0])
    retry.pending=(decision,before,0.)
    retry.target_sent=True
    retry.direct_released=0.
    retry.direct_target=(None,before,0.)
    for visual in ({},{'local_targeting_arrow':True}):
        assert not retry.recover_direct_miss(dict(before,visual=visual))
    idle=dict(before,visual={'local_targeting_arrow':False})
    assert not retry.recover_direct_miss(idle)
    clock[0]+=.2
    assert retry.recover_direct_miss(idle)
    assert retry.pending is None

    ctl=Controller(SimpleNamespace(direct_dispatch=True),None,None,tmp_path,practical=True,clock=lambda:9.)
    ctl.pending=(decision,before,0.);ctl.direct_released=0.;ctl.target_sent=True
    reader=LogReader(path,player_id=before['client']['local_player_id'])
    reader.state.balanced_async_blocks=True
    anchor=logs[0].stat().st_mtime
    results=[]
    with logs[0].open(encoding='utf-8-sig') as stream:
        for line in stream:
            reader.feed(line.rstrip(),anchor=anchor)
            cursor=reader.state.power_lines
            if cursor<212017:continue
            if cursor!=212017 and reader.state.options_position<=212017:continue
            current=reader.state.observe().to_dict()
            current['game_id']=before['game_id']
            snap=dict(game_id=before['game_id'],client=current,recovery_submissions=reader.state.recent_option_submissions,
                      recovery_options_position=reader.state.options_position)
            results.append(ctl.poll_pending(snap))
            if results[-1]!='waiting_receipt':break
    assert results[0]=='waiting_receipt'
    assert results[-1]=='externally_reconciled'
    assert ctl.pending is None and not ctl.halted
    record=json.loads(next((tmp_path/'other-hand-plays').glob('*.json')).read_bytes())
    assert (decision.binding.source,record['actual'],record['model_choice_applied'])==(8313,10510,False)
