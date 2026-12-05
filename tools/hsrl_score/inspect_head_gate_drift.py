"""Inspect hard economic-head gates on matched, frozen natural states."""

import argparse
from collections import Counter
import gzip
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from taverngym.entity_policy import EntityPolicy
from taverngym.ppo_train import MODEL

from audit_chain_cases import END, item_key, step
from unified_economy import load_head
from unified_economy_data import CARD_INDEX, game, obs


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def positions(state, seat, card):
    p = state["players"][seat]
    return [i for i, row in enumerate(p["hand"]) if item_key(row["item"]) == card]


def gather(research, plays):
    apple = CARD_INDEX["BG28_966"]
    result = []
    for path in sorted(research.glob("guided-snapshots-*.jsonl.gz")):
        panel = path.name.split("-")[-1].split(".")[0]
        trace = json.loads((research / f"guided-trace-{panel}.json").read_bytes())
        decisions = {r["seed"]: r["moves"] for r in trace["games"]}
        with gzip.open(path, "rt", encoding="utf8") as source:
            for row in map(json.loads, source):
                state, seed, seat, turn = (row[key] for key in ("state", "seed", "seat", "turn"))
                if state["phase"] != "Recruit" or not 1 <= turn <= 6:
                    continue
                if not positions(state, seat, apple) and all(item_key(slot["item"]) != apple for slot in state["players"][seat]["shop"]):
                    continue
                sim = game(state)
                for n, action in enumerate(decisions[seed][str(turn)]):
                    slots = positions(state, seat, apple)
                    if slots:
                        case = obs(sim, seat)
                        targets = [plays[i] for i in slots if case[2][plays[i]]]
                        if targets:
                            result.append((case, dict(seed=seed, turn=turn, decision=n, targets=targets,
                                                      actual=action, gold=state["players"][seat]["gold"])))
                    if action == END:
                        break
                    state = step(sim, seat, action)
                    assert state is not None
    return result


def threshold_witness(head, x, left, right, target):
    """Hold the whole game fixed and bracket the hard gate in raw-logit space."""
    mask = x[2].bool()
    lo, hi = 0., 1.
    slot = head.play.tolist().index(target)

    def evaluate(fraction):
        raw = torch.where(mask, torch.lerp(left, right, fraction), -1e9)
        vector, support = head.context(*x, raw)
        revised = head.revise(raw, vector, support, mask)
        return bool(support[9][0, slot]), raw[0, target].item(), revised[0, target].item()

    initial = evaluate(lo)[0]
    assert evaluate(hi)[0] != initial
    for _ in range(22):
        mid = (lo + hi) / 2
        if evaluate(mid)[0] == initial:
            lo = mid
        else:
            hi = mid
    before, after = evaluate(lo), evaluate(hi)
    return dict(left_fraction=lo, right_fraction=hi, apple_gate_left=before[0],
                apple_gate_right=after[0], raw_logit_step=after[1]-before[1],
                combined_logit_step=after[2]-before[2])


@torch.inference_mode()
def main(a):
    torch.set_num_threads(4)
    old, new = [], []
    for path, output in ((a.prior, old), (a.current, new)):
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        net = EntityPolicy(**MODEL).eval()
        net.load_state_dict(bundle["model"], strict=True)
        head = load_head(net, bundle["policy"])
        output.extend([net, head, bundle["iteration"]])
    assert old[1].state_dict().keys() == new[1].state_dict().keys()
    assert all(torch.equal(old[1].state_dict()[k], v) for k, v in new[1].state_dict().items())
    cases = gather(a.research, new[1].play.tolist())
    assert cases
    rows, totals = [], Counter()
    for start in range(0, len(cases), 128):
        segment = cases[start:start+128]
        batch = tuple(torch.from_numpy(np.stack(field)) for field in zip(*(c for c, _ in segment), strict=True))
        scores = []
        for net, head, _ in (old, new):
            raw = net(*batch).logits.float()
            context, support = head.context(*batch, raw)
            actual = head.revise(raw, context, support, batch[2])
            scores.append((raw, actual, support[9]))
        for i, (case, row) in enumerate(segment):
            legal = torch.from_numpy(case[2]).bool()
            old_full, new_full = (score[1][i] for score in scores)
            old_raw, new_raw = (score[0][i] for score in scores)
            raw_delta = (new_raw[legal] - old_raw[legal]).abs().max().item()
            full_delta = ((new_full/2).log_softmax(0)[legal] - (old_full/2).log_softmax(0)[legal]).abs().max().item()
            old_correction = (old_full[row["targets"]] - old_raw[row["targets"]]).tolist()
            new_correction = (new_full[row["targets"]] - new_raw[row["targets"]]).tolist()
            residual = max(abs(b-a) for a,b in zip(old_correction,new_correction,strict=True))
            totals["gate_changed"] += int(not torch.equal(scores[0][2][i], scores[1][2][i]))
            totals["correction_move_ge2"] += int(residual >= 2)
            totals["correction_move_ge8"] += int(residual >= 8)
            totals["greedy_changed"] += int(old_full.argmax() != new_full.argmax())
            witness = {}
            if not torch.equal(scores[0][2][i], scores[1][2][i]):
                target = max(zip(row["targets"], old_correction, new_correction, strict=True),
                             key=lambda item: abs(item[1]-item[2]))[0]
                target_slot = new[1].play.tolist().index(target)
                if scores[0][2][i, target_slot] != scores[1][2][i, target_slot]:
                    witness = threshold_witness(new[1], tuple(field[i:i+1] for field in batch),
                                                scores[0][0][i:i+1], scores[1][0][i:i+1], target)
            rows.append(dict(row, raw_max_delta=raw_delta, full_max_logp_delta=full_delta,
                             apple_correction_delta=residual, prior_correction=old_correction,
                             current_correction=new_correction, threshold=witness))
    result = dict(iterations=[old[-1],new[-1]], prior=digest(a.prior), current=digest(a.current),
                  cases=len(rows), games=len({r["seed"] for r in rows}), counts=totals,
                  median_apple_correction_delta=median(row["apple_correction_delta"] for row in rows),
                  examples=sorted(rows,key=lambda row:-row["apple_correction_delta"])[:12])
    with a.output.open("x", encoding="utf8") as target:
        target.write(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="examples"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("prior","current","research","output"):
        p.add_argument(key,type=Path)
    main(p.parse_args())
