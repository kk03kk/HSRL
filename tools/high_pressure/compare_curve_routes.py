"""Compare strength curves on identical templates using cohorts before the first changed combat."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from build_t12_pool import digest, read
from report_global_curve import load_rows, paired, profile, q


def by_turn(row):
    return {frame["turn"]:frame for frame in row["rounds"]}


def hammer(frame):
    return frame["tier"]==4 and "hammer" in frame.get("signatures", ())


def power(frame):
    return frame["attack"]+frame["health"]


def group_before_combat(a,b):
    if a is None or b is None:
        return "out_before_cohort"
    assert (a["tier"],a["attack"],a["health"])==(b["tier"],b["attack"],b["health"])
    if "signatures" not in a or "signatures" not in b:
        return "unobserved"
    assert a["signatures"]==b["signatures"]
    return "hammer_four" if hammer(a) else "other"


def endpoint(row):
    frame=row["rounds"][-1]
    tags=frame.get("signatures")
    return "hammer_four" if hammer(frame) else tags[0] if tags else "unobserved" if tags is None else "unclassified"


def summarize(base, run):
    old_pools=read(base/"pools/manifest.json")
    new_pools=read(run/"pools/manifest.json")
    spec=read(run/"eval-seeds.json")
    old, _, _, old_id, old_shards=load_rows(base,old_pools,spec)
    new, _, _, new_id, new_shards=load_rows(run,new_pools,spec)
    assert all(new_id[k]==old_id[k] for k in ("engine","policy","seed_manifest"))
    assert old["v6"]==new["v6"]
    first_changed=next(t for t,(a,b) in enumerate(zip(old_pools["ranges"],new_pools["ranges"],strict=True),1) if a!=b)
    for split in new_pools["splits"]:
        for t,info in new_pools["splits"][split]["turns"].items():
            old_provenance=old_pools["splits"][split]["turns"][t]["provenance"]
            for a,b in zip(old_provenance,info["provenance"],strict=True):
                assert all(a[k]==b[k] for k in ("seed","lobby","source","shields","poison","marked","race"))
                if int(t)<first_changed:
                    assert a["power"]==b["power"]
    old, new=old["curve"],new["curve"]
    routes=defaultdict(list)
    reaches=defaultdict(Counter)
    power_panels=defaultdict(lambda:defaultdict(list))
    t12=defaultdict(Counter)
    thresholds={12:4000,13:10000,14:15000,15:20000}
    above_threshold=defaultdict(Counter)
    for seed,row in old.items():
        candidate=new[seed]
        for k in ("installed","focal_combats"):
            assert [f for f in row["warband"][k] if f["turn"]<first_changed]==[f for f in candidate["warband"][k] if f["turn"]<first_changed]
        a,b=by_turn(row),by_turn(candidate)
        route=group_before_combat(a.get(first_changed),b.get(first_changed))
        routes[route].append(seed)
        if 12 in b and 12 not in a:
            t12["gained"][endpoint(candidate)]+=1
            t12["gained_rank"][candidate["rank"]]+=1
            if candidate["rank"]==1:
                t12["gained_champions"][endpoint(candidate)]+=1
        if 12 in a and 12 not in b:
            t12["lost"][endpoint(row)]+=1
            t12["lost_rank"][row["rank"]]+=1
        for t in range(9,21):
            reaches[t]["both" if t in a and t in b else "new_only" if t in b else "old_only" if t in a else "neither"]+=1
            for field,frames in (("old",a),("new",b)):
                if (frame:=frames.get(t)) is None:
                    continue
                entries=power_panels[t]
                p=power(frame)
                entries[field].append(p)
                route_at_turn='hammer' if hammer(frame) else 'other' if 'signatures' in frame else 'unknown'
                entries[f"{field}_{route_at_turn}"].append(p)
                if t in thresholds and p>=thresholds[t]:
                    above_threshold[t][f"{field}_{route_at_turn}"]+=1
                if t in a and t in b:
                    entries[f"{field}_matched"].append(p)

    cohorts={}
    for route, seeds in routes.items():
        cohorts[route]={"n":len(seeds)}
        for name,arm in (("old",old),("new",new)):
            subset=[arm[seed] for seed in seeds]
            cohorts[route][name]=dict(reached={t:sum(r["rounds"][-1]["turn"]>=t for r in subset)
                                               for t in (10,11,12,13,14,15,16)},
                                      ranks=Counter(r["rank"] for r in subset),
                                      champions=Counter(endpoint(r) for r in subset if r["rank"]==1))
    metrics={"score":paired(old,new)}
    for key,outcome in (
        ("champion",lambda r:r["rank"]==1),
        ("top2",lambda r:r["rank"]<=2),
        ("bottom2",lambda r:r["rank"]>=7),
        ("hammer_champion",lambda r:r["rank"]==1 and hammer(r["rounds"][-1])),
        ("other_champion",lambda r:r["rank"]==1 and not hammer(r["rounds"][-1])),
    ):
        metrics[key]=paired(old,new,outcome)
    for turn in (11,12,13,14,15,16):
        metrics[f"reach{turn}"]=paired(old,new,lambda r:r["rounds"][-1]["turn"]>=turn)
    receipt=dict(comparison=metrics, first_changed_turn=first_changed,
                 power={t:{name:{"n":len(xs),"q":q(xs)} for name,xs in p.items()}
                                           for t,p in power_panels.items()},
                 cohorts=cohorts, reached=reaches, t12=t12, previous_profile=profile(old),
                 thresholds=thresholds, above_threshold=above_threshold,
                 old_shards={p.name:digest(p) for p in old_shards},new_shards={p.name:digest(p) for p in new_shards})
    (run/"pressure-comparison.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(metrics,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("run",type=Path)
    a=p.parse_args()
    summarize(a.base,a.run)
