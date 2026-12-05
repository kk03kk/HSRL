"""Recover exact terminal boards from a completed global-curve evaluation."""

import argparse
import gzip
import json
from pathlib import Path
import sys

import taverngym as tg
import torch
from taverngym._core import WarbandBank


def capture(work, bank_run, shard):
    phase=work.parent/"37.2-autonomous-20261204/phase-c"
    v6=work.parent/"37.2-firestone-v6-20261203"
    sys.path.insert(0,str(phase))
    from anchored_checkpoint import load_policy
    from evaluate import runner
    from score import read, sha

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count()==1 and "H100" in torch.cuda.get_device_name()
    assert tg.build_is_current(str(bank_run/"source"))
    wheel=read(bank_run/"wheel.json")
    assert wheel["native_sha256"]==sha(bank_run/"package/taverngym/_core.abi3.so")
    bundle=phase/"final-policy.pt"
    evidence=bank_run/f"evaluation/shard-{shard}.json.gz"
    summary=read(bank_run/"evaluation-summary.json")
    assert summary["shards"][evidence.name]==sha(evidence)
    with gzip.open(evidence,"rt",encoding="utf8") as stream:
        archive=json.load(stream)
    pool=bank_run/"pools/holdout.jsonl"
    assert archive["identity"]["policy"]==sha(bundle)
    assert archive["identity"]["bank"]==sha(pool)
    specs=read(bank_run/"eval-seeds.json")[250*shard:250*(shard+1)]
    evaluator=runner(v6)
    native=evaluator.BcArena
    model,(iteration,_)=load_policy(bundle,evaluator)
    assert iteration==2734
    witness=None

    class Arena:
        @staticmethod
        def with_warbands(*args):
            nonlocal witness
            witness=native.with_warbands(*args)
            return witness

    evaluator.BcArena=Arena
    results=evaluator.play(specs,model,WarbandBank(str(pool)),"board-replay-t1")
    cards=read(v6/"source/crates/taverngym/data/cards-37.2.json")["cards"]
    ledger=[]
    for i,(row,ref) in enumerate(zip(results,archive["curve"]["rows"],strict=True)):
        for k in ("seed","seat","rank","lobby","actions","decisions","warband"):
            assert row[k]==ref[k], (row["seed"],k)
        frame=ref["rounds"][-1]
        tags=frame.get("signatures",[])
        if row["rank"]!=1 or (frame["tier"]==4 and "hammer" in tags):
            continue
        state=json.loads(witness.state_json(i))
        player=state["players"][row["seat"]]
        board=player["last_board"]
        assert (frame["attack"],frame["health"])==(sum(m["atk"] for m in board),sum(m["hp"] for m in board))
        assert frame["tier"]==player["tier"]
        crew=[]
        for m in board:
            c=cards[m["card"]&65535]
            crew.append(dict(card=c["normal"] or c["id"],name=c["name_zh"] or c["name"],tier=m["tier"],
                             atk=m["atk"],hp=m["hp"],golden=m["golden"],keywords=m["kw"],shield_hits=m["shield_hits"],
                             attachments=[cards[a&65535]["name_zh"] or cards[a&65535]["name"] for a in m["attached"]]))
        combat=next(f for f in ref["warband"]["focal_combats"] if f["turn"]==frame["turn"])
        if combat["opponent"] is not None:
            met=next(f for f in ref["warband"]["installed"] if (f["turn"],f["seat"])==(frame["turn"],combat["opponent"]))
        else:
            met=dict(ref["warband"].get("curve_ghosts",[])).get(frame["turn"])
        ledger.append(dict(seed=row["seed"],lobby=row["lobby"],mechanical_lobby=bool(row["lobby"]&16),
                           hero=cards[player["hero"]]["name_zh"],turn=frame["turn"],tier=frame["tier"],
                           attack=frame["attack"],health=frame["health"],power=frame["attack"]+frame["health"],
                           signatures=tags,combat=combat,enemy_power=met["power"] if met else None,
                           rounds=ref["rounds"],board=crew))
    dst=work/f"other-champions-{shard}.json"
    tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(ledger,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    tmp.replace(dst)
    print(shard,len(ledger),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=lambda p:Path(p).resolve())
    p.add_argument("bank_run",type=lambda p:Path(p).resolve())
    p.add_argument("shard",type=int)
    a=p.parse_args()
    capture(a.work,a.bank_run,a.shard)
