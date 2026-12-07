"""Compare frozen checkpoints on disjoint development and confirmation seeds."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
        f.write("\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(work, root, campaign):
    import torch

    release = read(root / "deploy/37.2-v3.0.json")
    hist = read(root / "deploy/37.2-v2.1.json")
    old = root / "artifacts/audits/37.2-v3-8941-explore-2h-01"
    models = {}

    def add(label, path, checksum):
        if digest(path) != checksum:
            raise ValueError(f"Different policy for {label}")
        models[label] = dict(path=str(path), sha256=checksum)

    add("8941", root / release["policy"]["path"], release["policy"]["sha256"])
    add("9835", old / "final-policy.pt", read(old / "endpoint.json")["policy_sha256"])
    for label, entries in [("6240", hist["campaign"]["endpoints"]), ("8455", hist["followup_segments"])]:
        entry = next(e for e in entries if e["iteration"] == int(label))
        add(label, root / entry["policy"], entry["policy_sha256"])
    mid = old.parent / "37.2-v21-system-audit/midpoint"
    add("M6984-7729", mid / "V2.1-midpoint-6984-7729.pt", read(mid / "receipt.json")["policy_sha256"])
    for n in (1, 2, 3):
        stage = campaign / f"seg{n}"
        end = read(stage / "endpoint.json")
        add(f"seg{n}", stage / "final-policy.pt", end["policy_sha256"])
        # The saved full checkpoint nearest the middle of each segment, irrespective of score.
        midpoint = (end["from_iteration"] + end["iteration"]) / 2
        candidates = [(int(p.stem.split("-")[1]), p) for p in (stage / "training").glob("snapshot-*.pt")]
        iteration, snap = min(candidates, key=lambda row: (abs(row[0]-midpoint), row[0]))
        checkpoint = torch.load(snap, map_location="cpu", weights_only=True)
        assert checkpoint["iteration"] == iteration and checkpoint["meta"] == end["config"]
        assert checkpoint["optimizer"]["state"] and checkpoint["next_game_seed"] == (
            end["next_game_seed"] - 256*(end["iteration"]-iteration))
        out = work / f"intermediate-{iteration}.pt"
        checksum = digest(snap)
        torch.save(dict(model=checkpoint["model"], iteration=iteration, meta=dict(source=end["config"]["source"]),
                        policy=dict(schema="main-model-only", source_sha256=checksum)), out)
        add(f"mid{n}", out, digest(out))
        models[f"mid{n}"].update(iteration=iteration, checkpoint=str(snap), checkpoint_sha256=checksum)
    write(work / "models.json", models)
    previous = set(read(root / release["artifacts"] / release["evaluation"]["seeds"]))
    for name, count, first in [("dev",600,6437202601207000000), ("confirm",3000,6437202601207100000)]:
        seeds = list(range(first, first+count))
        assert not previous.intersection(seeds)
        previous.update(seeds)
        # Only the private panel registration changes. Both use the original wheel, bank and evaluator.
        project = work / name
        (project / "deploy").mkdir(parents=True)
        write(project / "seeds.json", seeds)
        entry = {**release, "artifacts":str(root/release["artifacts"]),
                 "arena":{**release["arena"], "runtime":str(root/release["arena"]["runtime"])},
                 "evaluation":{**release["evaluation"], "games":count, "seeds":str(project/"seeds.json"),
                               "seeds_sha256":digest(project/"seeds.json")}}
        write(project/"deploy/37.2-v3.0.json", entry)
    write(work/"selection-contract.json", dict(
        dev="All three endpoints, all three prespecified midpoint snapshots, 8941, 9835, 6240, 8455 and M6984-7729.",
        confirm="8941, 9835, top two other development scores, plus best 3/6/9h endpoint if absent. "
                "Primary nominated challenger is the highest development scorer outside the two references.",
        score_weights=release["evaluation"]["score_weights"], greedy="CPU BF16, eight threads, 30-game dynamic batch"))


def evaluate_lane(work, panel, lane):
    from evaluate_v3 import evaluate
    models = read(work/"models.json")
    labels = list(models) if panel == "dev" else read(work/"nomination.json")["confirm"]
    project = work/panel
    seeds = read(project/"seeds.json")
    lanes = 20
    if not 0 <= lane < lanes:
        raise ValueError("Unknown lane")
    for label in labels:
        for index in range(lane, len(seeds)//30, lanes):
            out = project/label
            path = out/f"candidate-{index}.json.gz"
            if path.exists():
                continue
            evaluate(SimpleNamespace(project=project, policy=Path(models[label]["path"]), index=index,
                                     output=out, capture_boards=True))


def summarize(work, root, panel):
    import numpy as np
    from score_v3_exploration import load, summarize as group_metrics
    import sys
    sys.path.insert(0,str(root/"tools/hsrl_score"))
    from teaching_report import canonical_catalog, classify
    import gzip

    models = read(work/"models.json")
    project = work/panel
    entry = read(project/"deploy/37.2-v3.0.json")
    seeds = read(project/"seeds.json")
    labels = list(models) if panel=="dev" else read(work/"nomination.json")["confirm"]
    ledger = []
    for index in range(len(seeds)//30):
        with gzip.open(project/"8941"/f"candidate-{index}.json.gz","rt") as f:
            ledger.extend((row["seed"],row["seat"],row["lobby"]) for row in json.load(f)["rows"])
    assert [x[0] for x in ledger]==seeds and all(x[1]==x[0]%8 for x in ledger)
    common = dict(engine=entry["arena"]["engine"],bank=entry["arena"]["holdout_bank_sha256"],
                  seed_manifest=entry["evaluation"]["seeds_sha256"],precision=entry["evaluation"]["inference"])
    cards = read(root/"crates/taverngym/data/cards-37.2.json")["cards"]
    canon = canonical_catalog(cards)
    points = np.array(entry["evaluation"]["score_weights"])
    result, ranks = {}, {}
    for label in labels:
        rows = load(project/label, dict(common,policy_sha256=models[label]["sha256"]), ledger)
        ranks[label]=np.array([r["rank"] for r in rows])
        result[label]={}
        for key,subset in [("all",rows),("mech",[r for r in rows if r["lobby"]&16]),
                           ("no_mech",[r for r in rows if not r["lobby"]&16])]:
            result[label][key]=group_metrics(subset,points,cards,canon,classify)
        result[label]["ranks"]=np.bincount(ranks[label],minlength=9)[1:].tolist()
    lobby=np.array([x[2] for x in ledger])
    for label in labels:
        versus={}
        for other in labels:
            if other==label:continue
            versus[other]={}
            deltas=points[ranks[label]-1]-points[ranks[other]-1]
            for key,mask in [("all",np.ones(len(lobby),dtype=bool)),("mech",(lobby&16)!=0),("no_mech",(lobby&16)==0)]:
                _,codes=np.unique(lobby[mask],return_inverse=True)
                totals=np.bincount(codes,weights=deltas[mask])
                counts=np.bincount(codes)
                idx=np.random.default_rng(3728941).integers(len(counts),size=(6000,len(counts)))
                interval=np.quantile(totals[idx].sum(1)/counts[idx].sum(1),[.025,.975])
                versus[other][key]=dict(delta=deltas[mask].mean(),ci95=interval.tolist())
        result[label]["versus"]=versus
    write(project/"summary.json",result)
    if panel=="dev":
        ordered=sorted((k for k in labels if k not in ("8941","9835")),key=lambda k:-result[k]["all"]["score"])
        best_end=next(k for k in ordered if k.startswith("seg"))
        write(work/"nomination.json",dict(primary=ordered[0],confirm=list(dict.fromkeys(["8941","9835",*ordered[:2],best_end]))))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","dev","confirm","score-dev","score-confirm"])
    parser.add_argument("work",type=Path)
    parser.add_argument("campaign",type=Path)
    args=parser.parse_args()
    work=args.work.resolve()
    root=work.parents[2]
    if args.action=="prepare":
        prepare(work,root,args.campaign.resolve())
    elif args.action.startswith("score-"):
        summarize(work,root,args.action.split("-")[1])
    else:
        evaluate_lane(work,args.action,int(os.environ["SLURM_ARRAY_TASK_ID"]))
