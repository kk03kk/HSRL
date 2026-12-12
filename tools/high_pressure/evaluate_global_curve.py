"""Replay a fixed 1,000-game subset with the anchored 2734 policy."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys


def paths(work):
    audits = work.parent
    return audits / "37.2-firestone-v6-20261203", audits / "37.2-autonomous-20261204/phase-c"


def read(path):
    return json.loads(path.read_bytes())


def freeze(work):
    v6, _ = paths(work)
    lobbies = defaultdict(list)
    for row in read(v6 / "bank-seeds.json"):
        lobbies[row["lobby"]].append(row)
    assert len(lobbies) == 252 and set(map(len,lobbies.values())) == {8}
    chosen = []
    for has_mech in (False,True):
        groups = [lobby for lobby in lobbies if bool(lobby & 16)==has_mech]
        for index,lobby in enumerate(sorted(groups,key=lambda l:sha256(f"global-curve omit:{l}".encode()).digest())):
            rows = sorted(lobbies[lobby],key=lambda r:sha256(f"global-curve seed:{r['seed']}".encode()).digest())
            chosen.extend(rows[:3 if index<4 else 4])
    chosen.sort(key=lambda r:sha256(f"global-curve shard:{r['seed']}".encode()).digest())
    assert len(chosen)==1000 and sum(bool(r["lobby"]&16) for r in chosen)==500
    (work/"eval-seeds.json").write_text(json.dumps(chosen,indent=2)+"\n",encoding="utf8")


def verify_curve(rows, metadata, bounds, *, legacy_ghost_draw=False, finale_rank_lock=False):
    drawn = Counter()
    ranks = {}
    if finale_rank_lock:
        by_round = defaultdict(list)
        for (turn, donor), frame in metadata.items():
            by_round[turn].append((frame["power"], donor))
        for turn, ordered in by_round.items():
            for index, (_, donor) in enumerate(sorted(ordered)):
                ranks[turn, donor] = (2 * index + 1) * 1_000 // (2 * len(ordered))
    for row in rows:
        trace=row["warband"]
        assert trace["frames"]==len(trace["installed"])
        assert not any(trace.get(k) for k in ("splices","repeats","continued_boards","frozen_replays"))
        per_turn=defaultdict(set)
        ghosts=dict(trace.get("curve_ghosts",[]))
        finals = {f["turn"]: f for f in trace.get("curve_finales", [])}
        assert not finals or finale_rank_lock
        assert len(finals) == len(trace.get("curve_finales", []))

        def check(turn, frame, *, frozen=False):
            source=frame["source_turn"]
            if not frozen:
                if turn<=len(bounds):
                    assert turn==source
                elif len(bounds)>20:
                    assert source==len(bounds)
                else:
                    assert 18<=source<=20
            lo,hi=bounds[source-1]
            source_meta=metadata[source,frame["donor"]]
            assert lo<=frame["power"]==source_meta["power"]<=hi
            key=source,frame["donor"]
            assert key not in per_turn[turn]
            per_turn[turn].add(key)
            drawn["different_lobby"]+=source_meta["lobby"]!=row["lobby"]

        installed={}
        for f in trace["installed"]:
            assert f["seat"]!=row["seat"] and 1<=f["tier"]<=7
            key=f["turn"],f["seat"]
            assert key not in installed
            installed[key]=f
            final = finals.get(f["turn"])
            check(f["turn"], f, frozen=bool(final and final["frozen"]))
            drawn["live"]+=1
        if finale_rank_lock:
            counts = Counter(t for t, _ in installed)
            expected = {fight["turn"] for fight in trace["focal_combats"]
                        if fight["opponent"] is not None and counts[fight["turn"]] == 1
                        and (fight["turn"] - 1, fight["opponent"]) in installed}
            assert finals.keys() == expected, (row["seed"], sorted(finals), sorted(expected))
            first_anchor = None
            for t, detail in sorted(finals.items()):
                seat = detail["seat"]
                assert counts[t] == 1 and (t, seat) in installed
                previous, current = installed[t-1, seat], installed[t, seat]
                if first_anchor is None:
                    first_anchor = ranks[previous["source_turn"], previous["donor"]]
                assert detail["anchor_rank"] == first_anchor
                assert detail["previous_power"] == previous["power"]
                assert detail["drawn_rank"] == ranks[current["source_turn"], current["donor"]]
                assert current["power"] * 100 >= previous["power"] * 95
                if detail["frozen"]:
                    assert all(current[key] == previous[key] for key in ("source_turn","donor","power","tier"))
                    drawn["finale_frozen"] += 1
                else:
                    assert current["source_turn"] == t
                drawn["finale"] += 1
        last_installed={seat: t for t, seat in sorted(installed)}
        frozen_ghosts={}
        rounds={f["turn"]: f for f in row["rounds"]}
        for t,g in ghosts.items():
            if legacy_ghost_draw:
                check(t,g)
            else:
                seat, death = g["seat"], g["death_turn"]
                assert 0<death<=t and 0<=seat<8
                if seat in frozen_ghosts:
                    assert frozen_ghosts[seat]==g, (row["seed"],t,g)
                    drawn["ghost_reencounter"]+=1
                if seat==row["seat"]:
                    assert "donor" not in g and "source_turn" not in g
                    if death in rounds:
                        focal=rounds[death]
                        assert (g["power"],g["tier"])==(focal["attack"]+focal["health"],focal["tier"])
                    drawn["focal_ghost"]+=1
                else:
                    assert death<t and last_installed[seat]==death, (row["seed"],t,g)
                    origin=installed[death,seat]
                    assert all(g[k]==origin[k] for k in ("donor","source_turn","power","tier")), (row["seed"],t,g,origin)
                frozen_ghosts[seat]=g
                drawn["ghost_older_than_previous_round"]+=death<t-1
            drawn["ghost"]+=1
        for f in trace["focal_combats"]:
            t,opp=f["turn"],f["opponent"]
            assert (t in ghosts if opp is None else (t,opp) in installed)
    return drawn


def evaluate(work, index, *, legacy_ghost_draw=False):
    import taverngym as tg
    from taverngym._core import WarbandBank
    import torch

    v6, phase = paths(work)
    root=phase.parent
    sys.path[:0]=[str(phase),str(root/"reporting"),str(root/"donors/tools/high_pressure")]
    from anchored_checkpoint import load_policy
    from evaluate import runner
    from panel import BoardCapture
    from score import sha

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count()==1 and "H100" in torch.cuda.get_device_name()
    assert tg.build_is_current(str(work/"source"))
    wheel=read(work/"wheel.json")
    assert wheel["native_sha256"]==sha(work/"package/taverngym/_core.abi3.so")
    assert (tg.OBS_FLOATS,tg.OBS_CARDS,tg.N_ACTIONS)==(4131,130,335)
    official=read(phase/"score.json")["candidate"]
    bundle=phase/"final-policy.pt"
    assert sha(bundle)==official["checkpoint_sha256"] and official["iteration"]==2734
    specs=read(work/"eval-seeds.json")[250*index:250*(index+1)]
    assert len(specs)==250
    wanted={r["seed"] for r in specs}
    archived={}
    for name,digest in official["shard_sha256"].items():
        f=phase/"heldout"/name
        assert sha(f)==digest
        with gzip.open(f,"rt",encoding="utf8") as stream:
            b=json.load(stream)
        assert b["identity"]["checkpoint_sha256"]==official["checkpoint_sha256"]
        archived.update((r["seed"],r) for r in b["rows"] if r["seed"] in wanted)
    assert archived.keys()==wanted
    card_table=read(v6/"source/crates/taverngym/data/cards-37.2.json")["cards"]
    id_to_card={c["id"]:c for c in card_table}
    catalog={i:id_to_card[c.get("normal") or c["id"]]["dbf"] for i,c in enumerate(card_table)}
    evaluator=runner(v6)
    model,(iteration,_)=load_policy(bundle,evaluator)
    assert iteration==2734
    native=evaluator.BcArena
    receipt=read(work/"pools/manifest.json")
    holdout=receipt["splits"]["holdout"]
    metadata={(int(t),r["seed"]):r for t,b in holdout["turns"].items() for r in b["provenance"]}
    assert not wanted & {r["seed"] for r in metadata.values()}
    pool=work/"pools"/holdout["path"]
    assert sha(pool)==holdout["sha256"]
    base=read(v6/"banks/holdout.json")
    assert sha(base["bank"])==base["sha256"]
    result={}
    for field,path in (("v6",base["bank"]),("curve",str(pool))):
        witness=None

        class Arena:
            @staticmethod
            def with_warbands(*params):
                nonlocal witness
                witness=BoardCapture(native.with_warbands(*params),catalog,specs)
                return witness

        evaluator.BcArena=Arena
        rows=evaluator.play(specs,model,WarbandBank(path),"board-replay-t1")
        seen=witness.finish(rows)
        if field=="v6":
            for row in rows:
                ref=archived[row["seed"]]
                for key in ("seed","seat","lobby","rank","decisions","actions","warband"):
                    assert ref[key]==row[key], (row["seed"],key)
        drawn=verify_curve(rows,metadata,receipt["ranges"],legacy_ghost_draw=legacy_ghost_draw) if field=="curve" else {}
        result[field]=dict(rows=rows,board_capture=seen,draws=drawn)
    result["identity"]=dict(iteration=iteration,policy=official["checkpoint_sha256"],
        seed_manifest=sha(work/"eval-seeds.json"), engine=tg.build_info()["source_hash"],bank=holdout["sha256"],
        ghost_policy="current-round-draw" if legacy_ghost_draw else "death-turn-board")
    out=work/"evaluation"
    out.mkdir(exist_ok=True)
    dest=out/f"shard-{index}.json.gz"
    temp=dest.with_suffix(".partial")
    with gzip.open(temp,"wt",encoding="utf8",compresslevel=2) as f:
        json.dump(result,f,separators=(",",":"))
    temp.replace(dest)
    print(index,len(specs),result["curve"]["draws"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=lambda p:Path(p).resolve())
    parser.add_argument("shard",type=int,nargs="?")
    parser.add_argument("--legacy-ghost-draw",action="store_true")
    args=parser.parse_args()
    if args.shard is None:
        freeze(args.work)
    else:
        assert 0 <= args.shard < 4
        evaluate(args.work,args.shard,legacy_ghost_draw=args.legacy_ghost_draw)
