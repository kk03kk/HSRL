"""Fresh paired confirmation for the two predeclared observation-migration lineages."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import os
from unittest.mock import patch

import numpy as np
import torch
import taverngym as tg
from taverngym.entity_policy import EntityPolicy
from taverngym.ppo_train import MODEL
from taverngym._core import WarbandBank

from migrate_public_observation import COLUMNS, expand, probes
from release_policy import digest, read, write


LABELS = ("reference", "B24", "B312-R2")


def manifest(root, destination=None):
    from manifest import focus_assignment
    result = {}
    migration = read(root/"parents/migration.json")
    inherited = migration.get("inherited_public_iterations", 0)
    seed_offset = 200000000 + (inherited-4)*1000000 if inherited else 0
    if destination is not None:
        seed_offset = 2000000000
    for panel, start in (("mirror", 3722587412200000000), ("warband", 3722587412300000000)):
        start += seed_offset
        rows, counts = [], Counter()
        for seed in range(start, start + 100000):
            game = tg.Game(seed, tg.hsrl_config_json())
            lobby = json.loads(game.state_json())["lobby_races"]
            if counts[lobby] >= 4:
                continue
            counts[lobby] += 1
            rows.append((seed, lobby, None))
            if len(rows) == 1008:
                break
        assert len(counts) == 252 and set(counts.values()) == {4}
        result[panel] = (focus_assignment(rows) if panel == "mirror"
                         else [dict(seed=s,lobby=l,seat=s%8) for s,l,_ in rows])
    result["decision"] = {"reference":"qualified B24 with zero-initialized additional inputs",
        "B24_noninferiority_rank_margin":0.20, "B312_superiority_rank_gain":0.07,
        "maximum_top4_loss_percentage_points_per_panel":3, "cluster":"lobby",
        "weights":{"mirror":2, "warband":1}, "confidence":0.95, "games_per_panel":1008}
    if destination is not None:
        result["cohort"] = "development"
        development_seeds = {row["seed"] for panel in ("mirror","warband") for row in result[panel]}
        confirmation = read(root/"public-confirmation.json")
        held_out = {row["seed"] for panel in ("mirror","warband") for row in confirmation[panel]}
        if len(development_seeds) != 2016 or development_seeds & held_out:
            raise ValueError("Development games overlap the independent confirmation")
        for lineage in ("B24","B312-R2"):
            config = read(root/"training"/lineage/"summary.json")["config"]
            first = config["first_seed"]
            end = first + config["games"] * config["iterations"]
            if any(first <= seed < end for seed in development_seeds):
                raise ValueError("Development games overlap a reserved PPO training seed")
        for index in (root/"banks/train-tracks.json", root/"banks/holdout-tracks.json",
                      root/"development-eval/banks/development-tracks.json"):
            if not development_seeds.isdisjoint(map(int, read(index))):
                raise ValueError("Development games overlap donor games")
    write(destination or root/"public-confirmation.json", result)


def padded_2713(release):
    model = EntityPolicy(**MODEL).eval()
    path = release/"models/2713.pt"
    assert digest(path) == read(release/"qualification.json")["roster"]["2713"]["sha256"]
    old = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({k:(v if k in ("static_cards","rule_cards") else expand(k,old[k],v.shape))
                           for k,v in model.state_dict().items()})
    return model


def decision_response(model):
    # Compare identical held-out native observations with their witnessed new fields
    # removed. All old input columns, cards, masks and finite action comparisons stay fixed.
    samples = probes()
    removed = set(range(56,61))
    offset = 76
    for n, stride, existing in ((7,36,COLUMNS["minion_projection.weight"]),
                                (40,49,COLUMNS["item_projection.weight"]),
                                (7,11,COLUMNS["opponent_projection.weight"]),
                                (49,36,COLUMNS["minion_projection.weight"])):
        for _ in range(n):
            removed.update(offset+j for j in range(stride) if j not in existing)
            offset += stride
    assert offset == 4129
    peaks = []
    with torch.inference_mode():
        for floats, cards, mask in samples:
            features = torch.from_numpy(floats.copy())
            masked = features.clone()
            masked[sorted(removed)] = 0
            pair = torch.stack((features,masked))
            actions = torch.from_numpy(mask.copy()).repeat(2,1)
            logits = model(pair, torch.from_numpy(cards.copy()).repeat(2,1), actions).logits
            peaks.append(float((logits[0,actions[0]]-logits[1,actions[0]]).abs().max()))
    magnitudes = {}
    for name, columns in COLUMNS.items():
        weights = dict(model.named_parameters())[name].detach()
        extra = [i for i in range(weights.shape[1]) if i not in columns]
        magnitudes[name] = weights[:, extra].abs().amax(dim=0).tolist()
    return {"max_logit_change":max(peaks),"changed_probes":sum(x>1e-5 for x in peaks),
            "probes":len(peaks),"added_column_max_weight":magnitudes}


def assess(root, release, label, panel, development_iteration=None):
    import eval_frozen
    import score
    from evaluate import evaluate
    migration = read(root/"parents/migration.json")
    iteration = development_iteration or migration.get("qualification_iteration", 4)
    reference = "reference" if "reference" in migration["models"] else "B24"
    path = root/(f"parents/{reference}.pt" if label=="reference" else f"training/{label}/snapshot-{iteration:03}.pt")
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["meta"]["source"] == tg.build_info()["source_hash"]
    if label != "reference":
        assert state["iteration"] == iteration and state["optimizer"]["state"]
    model = EntityPolicy(**MODEL).eval()
    model.load_state_dict(state["model"])
    report = decision_response(model)
    if label != "reference":
        assert report["changed_probes"] > 0, "updated policy is insensitive to all available new inputs"
        assert all(max(v)>0 for v in report["added_column_max_weight"].values())
    area = root/"public-eval"
    spec = root/"public-confirmation.json"
    if development_iteration is not None:
        area = root/"development-eval"/f"iteration-{iteration:03}"
        spec = root/"development-eval/manifest.json"
    rows = read(spec)[panel]
    device = torch.device("cuda")
    model.to(device)
    dims = (tg.OBS_FLOATS,tg.OBS_CARDS,tg.N_ACTIONS,tg.N_CARDS)
    assert dims == (4131,130,335,4289)
    results = []
    dst = area/label
    dst.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = digest(path)
    common = dict(checkpoint_sha256=checkpoint_hash, panel=panel, manifest_sha256=digest(spec),
                  label=label, engine=tg.build_info()["source_hash"], response=report)
    if development_iteration is not None:
        common.update(cohort="development", iteration=iteration, evaluator_sha256=digest(Path(__file__)))
    opponent = padded_2713(release).to(device) if panel == "mirror" else None
    bank_dir, split = (root/"banks", "holdout") if development_iteration is None else (root/"development-eval/banks", "development")
    bank = WarbandBank(str(bank_dir/(split+".jsonl"))) if panel == "warband" else None
    tracks = read(bank_dir/(split+"-tracks.json")) if bank is not None else None
    if development_iteration is not None and bank is not None:
        common["donors_sha256"] = digest(bank_dir/"banks.sha256")
    # The frozen scorer's buffer dimensions were constants in two modules.
    # The evaluator runs in an isolated process and uses its installed wheel's layout.
    with patch.object(eval_frozen, "DIMS", dims), patch.object(score, "DIMS", dims):
        for start in range(0,len(rows),252):
            partial = dst / f"{panel}-{start}.json"
            batch = rows[start:start+252]
            if partial.is_file():
                prior=read(partial)
                assert all(prior[k]==v for k,v in common.items())
                completed=prior["rows"]
            elif panel=="mirror":
                completed=score.mirror(batch,opponent,model,device)
            else:
                assert not any(str(r["seed"]) in tracks for r in batch)
                completed=evaluate(model,[(r["seed"],r["lobby"]) for r in batch],
                                   bank,True,int(os.environ["SLURM_CPUS_PER_TASK"]),device,tracks)
            for expected, actual in zip(batch,completed,strict=True):
                assert all(actual[k]==v for k,v in expected.items())
                assert actual["initial_choice"] and 1<=actual["rank"]<=8
            if not partial.is_file():
                write(partial,{**common,"rows":completed})
            results.extend(completed)
            print(label,panel,len(results),flush=True)
    ranks = np.array([row["rank"] for row in results])
    metrics = dict(games=len(ranks), mean_rank=float(ranks.mean()),
                   top4=float(np.mean(ranks<=4)*100), wins=float(np.mean(ranks==1)*100))
    write(dst/(panel+".json"),{**common,"metrics":metrics,"rows":results})
    print(json.dumps(metrics), flush=True)


def summarize(root):
    conf=read(root/"public-confirmation.json")
    results, scores, top4 = {}, {}, {}
    for label in LABELS:
        means, top4[label], results[label] = {}, {}, {}
        for panel in ("mirror","warband"):
            result=read(root/"public-eval"/label/(panel+".json"))
            assert result["manifest_sha256"]==digest(root/"public-confirmation.json")
            by_lobby=defaultdict(list)
            for spec,row in zip(conf[panel],result["rows"],strict=True):
                assert all(row[k]==v for k,v in spec.items())
                by_lobby[spec["lobby"]].append(row["rank"])
            assert len(by_lobby)==252 and {len(r) for r in by_lobby.values()}=={4}
            ranks=np.array([by_lobby[k] for k in sorted(by_lobby)])
            means[panel]=ranks.mean(axis=1)
            top4[label][panel]=float(np.mean(ranks<=4)*100)
            results[label][panel]=dict(games=int(ranks.size),mean_rank=float(ranks.mean()),
                top4=top4[label][panel],wins=float(np.mean(ranks==1)*100),response=result["response"])
        scores[label]=(2*means["mirror"]+means["warband"])/3
    draws=np.random.default_rng(372258742).integers(252,size=(8192,252))
    comparisons={}
    for a,b in (("B24","reference"),("B312-R2","reference"),("B312-R2","B24")):
        diff=scores[b]-scores[a]
        comparisons[a+"/"+b]=dict(rank_gain=float(diff.mean()),simultaneous_ci=np.quantile(
            diff[draws].mean(axis=1),[.025/3,1-.025/3]).tolist())
    def top_ok(label):
        return all(top4[label][p]>=top4["reference"][p]-3 for p in ("mirror","warband"))
    deploy = "B24" if comparisons["B24/reference"]["simultaneous_ci"][0]>=-.20 and top_ok("B24") else "reference"
    if (comparisons["B312-R2/reference"]["rank_gain"]>=.07 and top_ok("B312-R2")
            and all(comparisons["B312-R2/"+b]["simultaneous_ci"][0]>0 for b in ("reference","B24"))):
        deploy="B312-R2"
    write(root/"public-eval/summary.json", dict(panels=results,comparisons=comparisons,deployment=deploy,
          accepted_new_inputs=deploy!="reference",manifest_sha256=digest(root/"public-confirmation.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("release",type=Path)
    parser.add_argument("mode",choices=("manifest","assess","summary","dev-manifest","dev-assess"))
    parser.add_argument("label",choices=LABELS,nargs="?")
    parser.add_argument("panel",choices=("mirror","warband"),nargs="?")
    parser.add_argument("--iteration", type=int)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    if args.mode=="manifest": manifest(args.root)
    elif args.mode=="dev-manifest":
        folder = args.root/"development-eval"
        folder.mkdir(exist_ok=True)
        manifest(args.root, folder/"manifest.json")
    elif args.mode=="dev-assess":
        if args.label not in ("B24","B312-R2") or args.panel is None or not 1 <= (args.iteration or 0) <= 96:
            parser.error("dev-assess needs a trained lineage, panel and a snapshot iteration from 1 to 96")
        assess(args.root,args.release,args.label,args.panel,args.iteration)
    elif args.mode=="assess": assess(args.root,args.release,args.label,args.panel)
    else: summarize(args.root)
