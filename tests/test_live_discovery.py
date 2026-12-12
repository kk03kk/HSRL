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
