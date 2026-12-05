"""Pair global-curve eval results to the archived v6 games and profile combat."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from random import Random
from statistics import mean

from build_t12_pool import digest, read
from build_global_curve import RANGES

REWARD = (10,5,0,-1,-2,-4,-7,-10)


def q(values):
    xs = sorted(values)
    if not xs:
        return None
    def at(fraction):
        x = fraction*(len(xs)-1)
        left = int(x)
        return xs[left]+(x-left)*(xs[min(left+1,len(xs)-1)]-xs[left])
    return {f"p{i}":at(i/100) for i in (10,25,50,75,90)}


def paired(a,b, outcome=lambda row: REWARD[row["rank"]-1]/10):
    assert set(a)==set(b)
    clusters=defaultdict(list)
    for seed,x in a.items():
        y=b[seed]
        assert (x["seat"],x["lobby"])==(y["seat"],y["lobby"])
        clusters[x["lobby"]].append(outcome(y)-outcome(x))
    groups=[(sum(clusters[k]),len(clusters[k])) for k in sorted(clusters)]
    rng=Random(27341000)
    values=[]
    for _ in range(8000):
        picked=rng.choices(groups,k=len(groups))
        values.append(sum(x for x,_ in picked)/sum(n for _,n in picked))
    values.sort()
    return dict(delta=sum(x for x,_ in groups)/len(a),
                delta_ci95=[values[round((len(values)-1)*i)] for i in (.025,.975)])


def score(rows):
    ranks=Counter(r["rank"] for r in rows.values())
    return dict(n=len(rows),ranks=ranks,
                score=sum(REWARD[k-1]*v for k,v in ranks.items())/(10*len(rows)),
                mean_rank=sum(k*v for k,v in ranks.items())/len(rows))


def low_power_hammer(board, bounds=RANGES):
    turn=board["turn"]
    floor=bounds[turn-1][0] if turn<=20 else bounds[17][0]
    return (board["tier"]==4 and "hammer" in board.get("signatures",())
            and board["attack"]+board["health"]<floor)


def profile(rows, bounds=RANGES):
    by_turn=defaultdict(list)
    terminal=defaultdict(Counter)
    champions_by_turn=Counter()
    for row in rows.values():
        trace=row["warband"]
        draws={(x["turn"],x["seat"]):x for x in trace["installed"]}
        ghosts=dict(trace.get("curve_ghosts",[]))
        fights={f["turn"]:f for f in trace["focal_combats"]}
        mechs=bool(row["lobby"]&16)
        last=row["rounds"][-1]
        tags=last.get("signatures")
        group=tags[0] if tags else "unknown" if tags is None else "unassigned"
        terminal[group].update(n=1,champion=row["rank"]==1,top4=row["rank"]<=4,mech_lobby=mechs)
        if row["rank"]==1:
            champions_by_turn[last["turn"]]+=1
        if tags and "hammer" in tags and last["tier"]==4:
            terminal["hammer_four"].update(n=1,champion=row["rank"]==1,top4=row["rank"]<=4)
            if low_power_hammer(last, bounds):
                terminal["low_hammer_four"].update(n=1,champion=row["rank"]==1,top4=row["rank"]<=4)
        for own in row["rounds"]:
            t=own["turn"]
            fight=fights.get(t)
            enemy=(ghosts.get(t) if fight["opponent"] is None else draws.get((t,fight["opponent"]))) if fight else None
            by_turn[t].append((row,own,fight,enemy))
    table={}
    for t,states in sorted(by_turn.items()):
        mechs=[s for s in states if s[0]["lobby"]&16]
        known=[s for s in mechs if "signatures" in s[1]]
        hammers=[s for s in known if "hammer" in s[1]["signatures"] and s[1]["tier"]==4]
        low=[s for s in hammers if low_power_hammer(s[1], bounds)]
        active=[(f,e) for _,_,f,e in states if f and f["opponent"] is not None]
        match=[(f,e) for _,_,f,e in states if f and e]
        lost=[f["damage"] for f,_ in active if f["outcome"]=="loss"]
        foe_stats=[f["mechanism"] for f,_ in match if f.get("mechanism") is not None]
        table[t]=dict(reached=len(states),own=q(o["attack"]+o["health"] for _,o,_,_ in states),
                      met_live=q(e["power"] for _,e in active if e),
                      met_all=q(e["power"] for _,e in match),
                      ghost_fights=sum(f is not None and f["opponent"] is None for _,_,f,_ in states),
                      active_results=Counter(f["outcome"] for f,_ in active),
                      active_loss_damage=mean(lost) if lost else None,
                      eliminated=sum(o["turn"]==r["rounds"][-1]["turn"] and r["rank"]!=1 for r,o,_,_ in states),
                      mech_reached=len(mechs),mech_classified=len(known),hammer_four=len(hammers),low_hammer_four=len(low),
                      low_hammer_combat=Counter(f["outcome"] for _,_,f,_ in low if f and f["opponent"] is not None),
                      foe_mechanism_n=len(foe_stats),
                      foe_mechanisms={k:sum(x[k]>0 for x in foe_stats)
                                      for k in ("shields_lost","venom_kills","deathrattles","reborns")})
    return dict(turns=table,terminal=dict(terminal),champions_by_turn=champions_by_turn)


def load_rows(work, pools, manifest):
    shards=sorted((work/"evaluation").glob("shard-*.json.gz"))
    assert len(shards)==4
    collected={"v6":{},"curve":{}}
    draws=Counter()
    coverage={"v6":Counter(),"curve":Counter()}
    for i,path in enumerate(shards):
        with gzip.open(path,"rt",encoding="utf8") as stream:
            data=json.load(stream)
        identity=data["identity"]
        assert identity["iteration"]==2734 and identity["seed_manifest"]==digest(work/"eval-seeds.json")
        assert identity["bank"]==pools["splits"]["holdout"]["sha256"]
        for field in collected:
            block=data[field]
            coverage[field].update(block["board_capture"])
            if field=="curve":
                draws.update(block["draws"])
            for s,row in zip(manifest[250*i:250*(i+1)],block["rows"],strict=True):
                assert all(row[k]==v for k,v in s.items()) and row["seed"] not in collected[field]
                collected[field][row["seed"]]=row
    assert all(len(rows)==1000 for rows in collected.values())
    return collected, coverage, draws, identity, shards


def main(work, baseline):
    pools=read(work/"pools/manifest.json")
    manifest=read(work/"eval-seeds.json")
    bounds=tuple(map(tuple,pools["ranges"]))
    collected, coverage, draws, identity, shards=load_rows(work,pools,manifest)
    if baseline is None:
        assert bounds==RANGES
    comparison=paired(collected["v6"],collected["curve"])
    strata={}
    for name,flag in (("non_mech",False),("mech",True)):
        picked={k:{seed:r for seed,r in rows.items() if bool(r["lobby"]&16)==flag}
                for k,rows in collected.items()}
        assert all(len(rows)==500 for rows in picked.values())
        strata[name]=dict(v6=score(picked["v6"]),curve=score(picked["curve"]),
                          paired=paired(picked["v6"],picked["curve"]))
    report=dict(arms={k:score(rows)|profile(rows) for k,rows in collected.items()},
                paired=comparison,strata=strata,board_coverage=coverage,curve_draws=draws,
                engine=identity["engine"],policy=identity["policy"],bank=identity["bank"],
                shards={p.name:digest(p) for p in shards},low_hammer_comparison_bounds=RANGES)
    if baseline is not None:
        base_pools=read(baseline/"pools/manifest.json")
        assert tuple(map(tuple,base_pools["ranges"]))==RANGES
        base, base_coverage, base_draws, base_identity, base_shards=load_rows(baseline,base_pools,manifest)
        for key in ("policy","engine","seed_manifest"):
            assert identity[key]==base_identity[key]
        assert collected["v6"]==base["v6"]
        unchanged=next((i for i,(low,high) in enumerate(zip(RANGES,bounds)) if low!=high),20)
        previous=base["curve"]
        revised=collected["curve"]
        for seed in previous:
            x,y=previous[seed],revised[seed]
            for field in ("installed","focal_combats"):
                early=lambda row:[f for f in row["warband"][field] if f["turn"]<=unchanged]
                assert early(x)==early(y), (seed,field)
            early_rounds=lambda row:[f for f in row["rounds"] if f["turn"]<=unchanged]
            assert early_rounds(x)==early_rounds(y),seed
        report["arms"]["previous_curve"]=score(previous)|profile(previous)
        report["board_coverage"]["previous_curve"]=base_coverage["curve"]
        report["previous_curve_draws"]=base_draws
        report["previous_curve_shards"]={p.name:digest(p) for p in base_shards}
        report["first_changed_turn"]=unchanged+1
        report["own_bound_low_hammer"]=profile(revised,bounds)["terminal"].get("low_hammer_four",{})
        report["vs_previous_curve"]={
            "score":paired(previous,revised),
            "win":paired(previous,revised,lambda r:r["rank"]==1),
            "bottom2":paired(previous,revised,lambda r:r["rank"]>=7),
            "reach14":paired(previous,revised,lambda r:r["rounds"][-1]["turn"]>=14),
            "low_hammer_win":paired(previous,revised,lambda r:r["rank"]==1 and low_power_hammer(r["rounds"][-1])),
        }
    (work/"evaluation-summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print({k:score(rows) for k,rows in collected.items()},comparison,draws,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=lambda p:Path(p).resolve())
    parser.add_argument("--baseline",type=lambda p:Path(p).resolve())
    args=parser.parse_args()
    main(args.work,args.baseline)
