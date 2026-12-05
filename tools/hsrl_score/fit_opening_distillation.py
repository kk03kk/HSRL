"""Test whether the core can absorb just the current head's opening guidance."""

import argparse
from collections import Counter
from copy import deepcopy
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F
from taverngym.ppo_train import make_model

from unified_economy import load_head
from unified_economy_data import CARD_INDEX, END, NAMES, game, obs
from audit_chain_cases import item_key


def rows(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        yield from map(json.loads, stream)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def batch_for(items):
    return tuple(torch.from_numpy(np.stack(field)).cuda() for field in zip(*items, strict=True))


def logits(model, head, data):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return head.apply(model(*data), *data).logits.masked_fill(~data[-1].bool(), -1e9)


@torch.inference_mode()
def routes(model, head, specs, *, record_targets=False):
    active = [(row, game(row["state"]), []) for row in specs]
    targets, results = [], {}
    apple, crew = (CARD_INDEX[key] for key in ("BG28_966", "PRE15_136260"))
    for _ in range(50):
        pending = []
        for index in range(0, len(active), 192):
            segment = active[index:index+192]
            states = [obs(engine, row["seat"]) for row,engine,_ in segment]
            prediction = logits(model, head, batch_for(states))
            selected = prediction.argmax(1).tolist()
            p = (prediction/2).softmax(1).cpu().numpy() if record_targets else None
            for j,((row, engine, trace),action) in enumerate(zip(segment,selected,strict=True)):
                seat = row["seat"]
                assert states[j][-1][action]
                if record_targets and states[j][-1].sum()>1:
                    targets.append((row["label"],states[j],p[j].copy()))
                if action == END:
                    player = json.loads(engine.state_json())["players"][seat]
                    played_crew = any((m["card"] & 65535)==crew for m in player["board"])
                    apple_kept = any(item_key(h["item"])==apple for h in player["hand"])
                    with_buff = ("cast_apple" in trace and "buy_crew" in trace
                                 and trace.index("cast_apple") < trace.index("buy_crew")
                                 and any((m["card"] & 65535)==crew and m["atk"]>=3 and m["hp"]>=4 for m in player["board"]))
                    results[row["seed"]] = dict(label=row["label"], crew=played_crew,
                        combo=played_crew and (apple_kept or with_buff), first=trace[0] if trace else "end",
                        empty_board_apple_only="buy_apple" in trace and not player["board"])
                    continue
                current = json.loads(engine.state_json())["players"][seat]
                name = NAMES[action]
                flag = name
                if match := re.fullmatch(r"Buy\((\d+)\)",name):
                    selected_card = item_key(current["shop"][int(match[1])]["item"])
                    flag = "buy_apple" if selected_card==apple else "buy_crew" if selected_card==crew else name
                elif match := re.fullmatch(r"Play \{ hand: (\d+), pos: \d+ \}",name):
                    if item_key(current["hand"][int(match[1])]["item"])==apple:
                        flag = "cast_apple"
                engine.step(seat,action)
                pending.append((row,engine,trace+[flag]))
        active = pending
        if not active:
            break
    assert not active and len(results)==len(specs)
    return targets, results


def summarize(results):
    tallies = {}
    for row in results.values():
        sums = tallies.setdefault(row["label"],Counter())
        sums["n"] += 1
        sums["combo"] += row["combo"]
        sums["first_apple"] += row["first"]=="buy_apple"
        sums["empty_board_apple_only"] += row["empty_board_apple_only"]
    return tallies


def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    seed=37204687
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    fit, dev = (list(rows(args.work/f"{split}.jsonl.gz")) for split in ("fit","dev"))
    assert {x["seed"] for x in fit}.isdisjoint(x["seed"] for x in dev)
    assert sum(x["label"]=="apple_crew" for x in fit)>=80 and sum(x["label"]=="apple_crew" for x in dev)>=35
    data=torch.load(args.policy,map_location="cpu",weights_only=True)
    endpoint=json.loads(args.endpoint.read_bytes())
    assert data["iteration"]==4687 and endpoint["policy_sha256"]==digest(args.policy)
    reference = make_model(data["model"],192)
    old_head = load_head(reference,data["policy"])
    student=make_model(data["model"],192)
    policy=deepcopy(data["policy"])
    reduced=load_head(student,policy)
    # This isolates the first purchase from teaching the entire chain at once
    # when the earlier ablation fails outside the verified opening.
    opening_outputs = 1 if args.purchase_only else 3
    with torch.no_grad():
        reduced.net[-1].weight[:opening_outputs].zero_()
        reduced.net[-1].bias[:opening_outputs].zero_()
    trainable = (("pointers.buy.","encoder.layers.6.","encoder.layers.7.","encoder.norm.")
                 if args.purchase_only else
                 ("scalar_actions.","pointers.","pair_context.","encoder.layers.7.","encoder.norm."))
    for name, value in student.named_parameters():
        value.requires_grad_(name.startswith(trainable))
    opening, _ = routes(reference,old_head,fit,record_targets=True)
    ordinary=[]
    for idx in range(3):
        for row in rows(args.research/f"guided-snapshots-{idx}.jsonl.gz"):
            if row["turn"]>=3 and rng.random()<.24:
                case=obs(game(row["state"]),row["seat"])
                if case[-1].sum()>1:
                    ordinary.append(case)
    controls=[]
    with torch.inference_mode():
        for i in range(0,len(ordinary),128):
            batch=ordinary[i:i+128]
            prediction=(logits(reference,old_head,batch_for(batch))/2).softmax(1).cpu().numpy()
            controls.extend((x,q.copy()) for x,q in zip(batch,prediction,strict=True))
    positive=[(x,p) for label,x,p in opening if label=="apple_crew"]
    negative=[(x,p) for label,x,p in opening if label!="apple_crew"]
    assert positive and negative and len(controls)>=200
    optimizer=torch.optim.AdamW([a for a in student.parameters() if a.requires_grad],lr=9e-6,weight_decay=0)
    for i in range(args.steps):
        picked=[]
        for pool,n in ((positive,36),(negative,28),(controls,64)):
            picked.extend(pool[j] for j in rng.integers(len(pool),size=n))
        x=batch_for([case for case,_ in picked])
        q=torch.from_numpy(np.stack([p for _,p in picked])).cuda()
        logp=F.log_softmax(logits(student,reduced,x)/2,dim=1)
        per=-(q*logp).sum(1)
        loss=per[:36].mean()+per[36:64].mean()+per[64:].mean()
        if args.purchase_only:
            # Keep pressure on the negatives that the current student would
            # misplay most, even when many easy anchors dilute their mean loss.
            loss = loss + per[36:64].topk(7).values.mean()
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(),.8,error_if_nonfinite=True)
        optimizer.step()
        if i in (0,args.steps-1): print("opening_fit",i+1,float(loss.detach()),flush=True)
    enrollment={
        "teacher":routes(reference,old_head,dev)[1],
        "before_ablated":routes(reference,reduced,dev)[1],
        "student_ablated":routes(student,reduced,dev)[1],
    }
    metrics={name:summarize(result) for name,result in enrollment.items()}
    before,after=metrics["teacher"],metrics["student_ablated"]
    enough=after["apple_crew"]["combo"]>=.85*before["apple_crew"]["combo"]
    general=summarize(enrollment["before_ablated"])
    improved=after["apple_crew"]["combo"]>general["apple_crew"]["combo"]
    safe=after["apple_without_crew"]["empty_board_apple_only"]<=before["apple_without_crew"]["empty_board_apple_only"]+1
    status="whole-game-validation-needed" if enough and improved and safe else "opening-gate-failed"
    args.output.mkdir(exist_ok=False,parents=True)
    policy["economy"]={k:v.detach().cpu() for k,v in reduced.state_dict().items()}
    policy["opening_distillation_parent"]=endpoint["policy_sha256"]
    chosen=args.output/"policy.pt"
    torch.save(dict(data,model={k:v.detach().cpu() for k,v in student.state_dict().items()},policy=policy),chosen)
    report=dict(iteration=data["iteration"],policy_sha256=digest(chosen),source=endpoint["policy_sha256"],decision=status,
                opening_outputs_removed=opening_outputs,
                fit_state_counts=[len(positive),len(negative),len(controls)],metrics=metrics,steps=args.steps)
    (args.output/"fit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("policy","endpoint","work","research","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--steps",type=int,default=370)
    cli.add_argument("--purchase-only",action="store_true")
    main(cli.parse_args())
