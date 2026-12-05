"""Compare historical core policies on identical 37.2 development states."""

import argparse
from collections import defaultdict
import gzip
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
import taverngym as tg

from measure_chain_options import alternatives
from taverngym.entity_policy import EntityPolicy
from taverngym.ppo_train import MODEL
from unified_economy import load_head
from unified_economy_data import game, obs


def records(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        yield from map(json.loads, stream)


def data(research):
    cases = []
    for row in records(research / "opening-purchase/dev.jsonl.gz"):
        if row["label"] != "apple_crew":
            continue
        state = row["state"]
        tensors = obs(game(state), row["seat"])
        for category, actions in alternatives(state, row["seat"], tensors[-1]):
            cases.append((category, tensors, actions))
    for index in range(5):
        for row in records(research / f"guided-snapshots-{index}.jsonl.gz"):
            if row["turn"] != 3 or row["state"]["phase"] != "Recruit":
                continue
            state = row["state"]
            tensors = obs(game(state), row["seat"])
            for category, actions in alternatives(state, row["seat"], tensors[-1]):
                cases.append((category, tensors, actions))
    for index in (3, 4):
        for row in records(research / f"findings-{index}.jsonl.gz"):
            if row["verified"] and row["bad"][0] != row["good"][0]:
                category = "verified_order"
            elif row["category"] in ("armor_play", "armor_buy"):
                category = "questionable_armor_alternative"
            else:
                continue
            tensors = obs(game(row["state"]), row["seat"])
            if tensors[-1][row["good"][0]]:
                cases.append((category, tensors, row["good"][:1]))
    return cases


@torch.inference_mode()
def inspect(model, head, cases):
    groups = defaultdict(list)
    for start in range(0, len(cases), 128):
        segment = cases[start:start+128]
        batch = tuple(torch.from_numpy(np.stack(field)) for field in zip(*(x[1] for x in segment), strict=True))
        raw = model(*batch)
        choices = {"core": raw.logits}
        if head is not None:
            choices["full"] = head.apply(raw, *batch).logits
        for arm, logits in choices.items():
            probs = (logits/2).softmax(1)
            for i, (category, tensors, actions) in enumerate(segment):
                assert all(tensors[-1][action] for action in actions)
                groups[category, arm].append((float(probs[i, actions].sum()),
                                             float(logits[i].max()-logits[i, actions].max()),
                                             int(logits[i].argmax()) in actions))
    summary = defaultdict(dict)
    for (category, arm), rows in groups.items():
        summary[category][arm] = dict(n=len(rows), median_p2=median(row[0] for row in rows),
                                      median_best_gap=median(row[1] for row in rows),
                                      top1=sum(row[2] for row in rows))
    return summary


def main(args):
    assert tg.build_info()["source_hash"] == "12fa9cbb4e90ee40"
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    samples = data(args.research)
    assert len(samples) > 250
    result = {}
    for label, path, expected in json.loads(args.checkpoints.read_bytes()):
        with Path(path).open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == expected, label
        bundle = torch.load(path, map_location="cpu", weights_only=False)
        model = EntityPolicy(**MODEL).eval()
        model.load_state_dict(bundle["model"], strict=True)
        policy = bundle.get("policy", {})
        guide = load_head(model, policy) if policy.get("schema") == "unified-economy-2" else None
        report = inspect(model, guide, samples)
        result[label] = report
        print(label, json.dumps(report), flush=True)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("research", "checkpoints", "output"):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
