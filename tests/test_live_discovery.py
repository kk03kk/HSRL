"""Exercise the actual selection, measured plan, stale frames and server ledger without input."""
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def live(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools/live_replay"))
    monkeypatch.syspath_prepend(str(ROOT / "desktop"))


def offer():
    return dict(game_id="g", phase="choice", ready=True, local_player_id=5,
                choices=[dict(entity_id=i, card_type="MINION", card_id=str(i)) for i in (71, 72, 73)],
                actions=[dict(kind="choose", choice_id=6, source=i, evidence="server_choices")
                         for i in (71, 72, 73)],
                interaction=dict(mode="choice", protocol="server_single", owner=5, request_id=6,
                                 min_select=1, max_select=1, choice_type="GENERAL"))


def test_title_independent_measured_hit_requires_complete_owned_row():
    from legacy_client.live.choice_ui import discovery_hit
    data = offer()
    proof = dict(visible=True, kind=2, entities=[71, 72, 73], discover_banner=False,
                 boxes=[(.19, .31, .16, .25), (.41, .31, .16, .25), (.64, .31, .16, .25)],
                 rails=[[1., .97]]*3, evidence="paired_straight_discovery_rails_at_every_calibrated_hit;golden frames allowed")
    assert discovery_hit(data, proof, 73) == pytest.approx((.72, .435))
    for change in [dict(visible=False), dict(dim_entity=73), dict(entities=[73,72,71]),
                   dict(boxes=proof["boxes"][:-1]), dict(rails=[[1., 1.], [1., .31], [1., 1.]]),
                   dict(boxes=[proof["boxes"][2]]*3), dict(kind=8)]:
        assert discovery_hit(data, dict(proof, **change), 73) is None
    assert discovery_hit(dict(data, local_player_id=4), proof, 73) is None
    assert discovery_hit(dict(data, timewarp_menu=True), proof, 73) is None


def test_discovery_authorization_and_shared_playback(tmp_path):
    from legacy_client.live.contracts import Blocked, Binding
    from legacy_client.live.pipeline import LivePipeline,direct_layout_zones
    data = dict(offer(), hand=[])
    choose = Binding(32, "choose", source=73, choice_id=6)
    assert direct_layout_zones(dict(client=data), choose) == ()
    pipe = LivePipeline(None,None,None,{},SimpleNamespace(direct_dispatch=True),lambda:None,tmp_path)
    pipe.check_direct_authorization(dict(client=data),dict(client=data),choose)
    for change in [dict(local_player_id=1), dict(actions=[]), dict(choice_sends={"6": [73, 300]}),
                   dict(warnings=["missing"]), dict(interaction=dict(data["interaction"],request_id=7))]:
        with pytest.raises(Blocked):
            pipe.check_direct_authorization(dict(client=data),dict(client=dict(data, **change)),choose)


def test_no_wait_for_unchanged_buy_slot_only(tmp_path):
    from legacy_client.live.contracts import Binding, Blocked
    from legacy_client.live.pipeline import LivePipeline
    pipe = LivePipeline(None,None,None,{},SimpleNamespace(direct_dispatch=True),lambda:None,tmp_path)
    def state(ids):
        row = tuple((i,n,str(i)) for n,i in enumerate(ids,1))
        return dict(game_id="g", client=dict(turn=5,hand=[],board=[],
                    shop=[dict(entity_id=i,position=n,card_id=c) for i,n,c in row]),
                    playback_objects=dict(shop=dict(ready=True,expected=row,observed=row)))
    buy=Binding(8,"buy",source=10)
    pipe.last_pressed_layout=pipe.pressed_layout(state([10,11]))
    pipe.check_playback_layout(state([10,12]),buy)
    for ids in ([10],[10,11,12],[12,10],[11,12]):
        with pytest.raises(Blocked):
            pipe.check_playback_layout(state(ids),buy)
    pipe.unsettled_rows["shop"]=True
    with pytest.raises(Blocked):
        pipe.check_playback_layout(state([10,12]),buy)


def test_discovery_wait_uses_child_request_even_if_parent_pending():
    from legacy_client.live.execution_status import WaitTracker
    clock=[0.]
    tracker=WaitTracker(lambda:clock[0])
    pending=(SimpleNamespace(binding=SimpleNamespace(source=88,choice_id=None)),)
    data=offer()
    def measure():
        return tracker.update("waiting for visible model-selected discovery",data,pending)
    assert measure()["wait_code"]=="choice_visibility"
    clock[0]=4.
    assert measure()["waiting_seconds"]==4
    data["interaction"]["request_id"]+=1
    assert measure()["waiting_seconds"]==0


def test_archived_real_discoveries_to_mouse_plan(monkeypatch,tmp_path):
    folder=ROOT/"runs/live/client/artifacts/runs/20261212-214810-074455/match-0001"
    if not (folder/"decisions-full.jsonl.gz").exists():
        pytest.skip("local match archive unavailable")
    from PIL import Image
    from live_session import RELEASE
    monkeypatch.syspath_prepend(str(RELEASE/"ocr-site"))
    from legacy_client.live.contracts import Binding,Blocked
    from legacy_client.live.frame_gate import FrameGate,inside_hit
    from legacy_client.live.pipeline import LivePipeline
    profile=json.loads((ROOT/"desktop/legacy_client/258741.json").read_bytes())
    window=SimpleNamespace(dpi=profile["dpi"],token=lambda:"window")
    backend=SimpleNamespace(capture=lambda:(image,window))
    gate=FrameGate(backend,profile,clock=lambda:1.)
    reader=SimpleNamespace(poll=lambda:snap,live_tail_current=lambda:True)
    pipe=LivePipeline(reader,None,backend,profile,SimpleNamespace(direct_dispatch=True),lambda:None,tmp_path,gate=gate)
    pipe.project=lambda data:data
    pipe.finish=lambda data,visual,**kwargs:dict(data,visual=visual)
    with gzip.open(folder/"decisions-full.jsonl.gz","rt",encoding="utf8") as stream:
        records=[a for a in map(json.loads,stream) if a["event"]=="decision"]
    for request in range(6,10):
        row=next(a for a in records if a["decision"]["binding"]["choice_id"]==request)
        snap=row["snapshot"]
        snap["visual"]["window_token"]="window"
        binding=Binding(**row["decision"]["binding"])
        if request==6:
            image=Image.new("RGB",tuple(profile["client_size"]))
            with pytest.raises(Blocked):
                gate.direct_admit(snap,None,binding)
        else:
            with pytest.raises(Blocked):
                gate.direct_admit(snap,None,binding)
        image=Image.open(folder/f"visual-evidence/choice-wait-{request}.jpg").convert("RGB")
        admitted=pipe.check_action(snap,binding)
        pipe.pre_press(admitted)
        visual=admitted["visual"]
        target=visual["discover_direct_hit"]
        proof=visual["choice_ui"]
        assert [e for e,b in zip(proof["entities"],proof["boxes"]) if inside_hit(target,b)]==[binding.source]
        plan=gate.geometry.plan(SimpleNamespace(binding=binding),dict(snap,visual=visual))
        assert plan[0]==("click",list(target))
        sent=dict(snap["client"].get("choice_sends",{}))
        sent[str(request)]=[binding.source,1]
        snap=dict(snap,client=dict(snap["client"],choice_sends=sent))
        with pytest.raises(Blocked):
            pipe.pre_press(admitted)


def test_report_includes_never_pressed_requests_and_deduplicates_replanning():
    from legacy_client.live.trace import _choice_delivery
    def decision(key, req, at):
        return dict(game_id="g", decision_id=key, turn=6, at=at, kind="choose", choice_id=req)
    ds=[decision("a",6,0),decision("b",6,2),decision("c",7,7)]
    es=[dict(decision_id="b",status="blocked_before_gesture",at=4,error="waiting for discovery"),
        dict(decision_id="c",physical=True,at=7.15),dict(decision_id="c",outcome="applied",at=7.8)]
    result=_choice_delivery(ds,es)
    assert (result["requests"],result["sent"],result["confirmed"])==(2,1,1)
    assert result["no_gesture"]==[6]
    assert result["details"][0]["before_send_observed_seconds"]==4


def test_public_progress_reaches_the_correct_features():
    from legacy_client.live.projection import rogers_remaining
    from recruit_cards import public_mission_progress
    import observation
    base=dict.fromkeys((k for k,_ in observation.MINION),0)
    base.update(keywords=[],races=[],granted_summons=0,mission_progress=0)
    tags=dict(BACON_MISSION="1",TAG_SCRIPT_DATA_NUM_2="5")
    for remaining in range(6):
        tags["TAG_SCRIPT_DATA_NUM_1"]=str(remaining)
        for cid in ("PRE15_134513","BG37_001"):
            v=public_mission_progress(cid,tags)
            assert observation.minion(dict(base,mission_progress=v),4707)[32]==(5-remaining)/5
    assert public_mission_progress("BG35_814",tags) is None
    assert public_mission_progress("BG37_001",dict(tags,TAG_SCRIPT_DATA_NUM_2="1")) is None
    for cid in ("BG33_823","BG33_823_G"):
        for n in (9,10):
            v=rogers_remaining(dict(card_id=cid,tags=dict(TAG_SCRIPT_DATA_NUM_1="3",TAG_SCRIPT_DATA_NUM_3=str(n))))
            assert observation.minion(dict(base,displayed_progress=v),4707)[40:]==[1.,.3]
    assert observation.minion(base,4707)[40:]==[0.,0.]

def test_options_boundary_power_tags_are_local_and_directional():
    from legacy_client.live.legacy_protocol.power import PowerState, Kind
    from legacy_client.live.verification import settled_activation
    state = PowerState(4)
    root = dict(kind=Kind.HERO_POWER, source=135)
    state.block_stack.append(dict(action=root))
    for eid, tag in [(134, "EXHAUSTED"), (135, "HEROPOWER_ACTIVATIONS_THIS_TURN"), (135, "EXHAUSTED")]:
        state.feed(f"D 12:00:00.00 GameState.DebugPrintPower() - TAG_CHANGE Entity={eid} tag={tag} value=1")
    assert [x[0] for x in root["entity_changes"]] == [135, 135]
    binding = SimpleNamespace(kind="hero_power", source=135, target=None, sub_option_id=None, option_id=3)
    decision = SimpleNamespace(binding=binding)
    old = dict(local_player_id=4, turn=12, log_position=10, mode="GT_BATTLEGROUNDS")
    receipt = dict(root, complete=False, closed_by="next_options", block_type="PLAY",
                   started_at_log_position=12, log_position=15,
                   submission=dict(source=135, owner=4, sub_option_id=-1, target=0,
                                   option_id=3, position=0, log_position=11))
    assert settled_activation(decision, old, old, receipt, ())
    receipt["submission"]["owner"] = 5
    assert not settled_activation(decision, old, old, receipt, ())
    receipt["submission"]["owner"] = 4
    receipt["entity_changes"] = [(135, "EXHAUSTED", "1", "0")]
    assert not settled_activation(decision, old, old, receipt, ())


def test_branch_rigid_translation_needs_exactly_four_rails():
    import numpy as np
    from legacy_client.live.branch_ui import translated_row
    hits = [(.36, .44), (.64, .44)]
    mask = np.zeros((625, 1000), dtype=np.uint8)
    for x in (130, 290, 410, 570):
        mask[200:380, x-5:x+6] = 255
    boxes = translated_row(mask, hits)
    assert [x+w/2 for x,y,w,h in boxes] == pytest.approx([.21, .49])
    mask[:, 565:576] = 0
    assert not translated_row(mask, hits)
    mask[:, 565:576] = mask[:, 705:716] = 255
    assert not translated_row(mask, hits)


def test_compact_left_branch_needs_two_complete_matching_frames():
    import numpy as np
    from legacy_client.live.branch_ui import compact_left_row, translated_row
    mask = np.zeros((625, 1000), dtype=np.uint8)
    hits = [(.357, .4375), (.639, .4375)]
    for x in (71, 232, 274, 435):
        mask[190:380, x-5:x+6] = 255
    mask[190:200, 71:232] = 255
    assert not compact_left_row(mask, hits[0][1])
    mask[190:200, 274:435] = 255
    assert not translated_row(mask, hits)
    boxes = compact_left_row(mask, hits[0][1])
    assert [x+w/2 for x,y,w,h in boxes] == pytest.approx([.1515, .3545])
    assert not compact_left_row(np.roll(mask, 255, axis=1), hits[0][1])
    mask[190:380, 530:541] = 255
    assert not compact_left_row(mask, hits[0][1])
    mask[:, 530:541] = mask[:, 430:441] = 0
    assert not compact_left_row(mask, hits[0][1])


def test_compact_left_branch_recheck_preserves_actual_entities_and_hits():
    pytest.importorskip("cv2")
    from PIL import Image, ImageDraw
    from legacy_client.live import branch_ui, practical
    profile = json.loads((ROOT / "desktop/legacy_client/258741.json").read_bytes())
    image = Image.new("RGB", (1000, 625))
    draw = ImageDraw.Draw(image)
    for x in [71, 274]:
        draw.rectangle((x-5, 190, x+166, 380), outline="lime", width=11)
    cards = [dict(entity_id=i, card_id="option") for i in (21, 22)]
    source = dict(entity_id=20, card_id="BG32_237", card_type="MINION", controller=1)
    data = dict(game_id="g", turn=11, hand=[source], board=[], shop=[], controls=[],
                choices=[], branches=cards, phase="recruit")
    binding = SimpleNamespace(source=20, branches=[(21, 0, "NONE", ()), (22, 1, "NONE", ())])
    pending = (SimpleNamespace(binding=binding, game_id="g"), dict(client=data), 0)
    proof = branch_ui.inspect(image, profile, data, pending)
    assert proof["visible"] and proof["entities"] == [21, 22]
    interaction = dict(mode="branch", source_entity=20, authority="pinned_server_subOptions")
    pinned = dict(data, choices=cards, interaction=interaction)
    assert branch_ui.inspect(image, profile, pinned, pending) == proof
    points, _ = practical.PracticalGeometry(profile).locations(
        dict(client=pinned, view=dict(pending=3), visual=dict(branch_ui=proof)))
    assert [points[f"entity:{i}"][0] for i in (21, 22)] == pytest.approx([.1515, .3545])
    for changed in (dict(pinned, choices=cards[::-1]), dict(pinned, turn=12),
                    dict(pinned, interaction=dict(mode="choice"))):
        assert not branch_ui.inspect(image, profile, changed, pending).get("visible")


def test_trinket_recheck_rejects_changed_panel_and_confirm(monkeypatch):
    from legacy_client.live import frame_gate, choice_ui, practical
    from legacy_client.live.contracts import Blocked
    gate = frame_gate.FrameGate(None, {})
    gate.admitted_binding = SimpleNamespace(kind="choose", source=2)
    row = dict(visible=True, kind=6, entities=[1,2,3,4],
               boxes=[(.1+i*.2,.4,.16,.18) for i in range(4)])
    snap = dict(client={}, visual=dict(choice_ui=row, trinket_hit=(.38,.49)), action_profile="37.2-hsrl")
    monkeypatch.setattr(gate, "_recheck_capture", lambda *_: (None, None))
    monkeypatch.setattr(choice_ui, "inspect", lambda *_: row)
    gate.recheck_choice(snap)
    row["visible"] = False
    with pytest.raises(Blocked):
        gate.recheck_choice(snap)
    row["visible"] = True
    snap["visual"].update(confirm_enabled=True, confirm_button=dict(mean=100), trinket_hit=(.5,.697))
    monkeypatch.setattr(practical, "confirm_button_stats", lambda *_: dict(mean=100))
    gate.recheck_choice(snap)
    monkeypatch.setattr(practical, "confirm_button_stats", lambda *_: dict(mean=40))
    with pytest.raises(Blocked):
        gate.recheck_choice(snap)
