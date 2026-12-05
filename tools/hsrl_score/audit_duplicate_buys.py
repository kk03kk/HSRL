"""Compare policy scores for purchases that produce the same immediate observation."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from taverngym.entity_policy import EntityPolicy
from taverngym.ppo_train import MODEL

from audit_chain_cases import item_key
from smooth_economy_boundary import SmoothEconomyBoundary
from unified_economy import load_head
from unified_economy_data import ACTIONS, CATALOG, game, obs


def same_observed_result(state, seat, a, b):
    branches = [game(state), game(state)]
    for branch, action in zip(branches, (a, b), strict=True):
        assert branch.legal_mask(seat)[action]
        branch.step(seat, action)
    return all(np.array_equal(a, b) for a, b in zip(*(obs(branch, seat) for branch in branches), strict=True))


def visible_minion(offer):
    minion = offer["item"].get("Minion")
    if minion is None:
        return None
    return {key: value for key, value in minion.items() if key != "eid"}


def scan(folder):
    counts = Counter()
    samples = []
    for path in sorted(folder.glob("guided-snapshots-*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf8") as stream:
            for row in map(json.loads, stream):
                state, seat = row["state"], row["seat"]
                if state["phase"] != "Recruit" or not 1 <= state["turn"] <= 10:
                    continue
                counts["recruit_turns"] += 1
                shop = state["players"][seat]["shop"]
                visible = [visible_minion(offer) for offer in shop]
                for i, (x, y) in enumerate(zip(visible, visible[1:])):
                    if x is None or x != y or shop[i].get("frozen") != shop[i+1].get("frozen"):
                        continue
                    cid = item_key(shop[i]["item"])
                    if cid < 0 or CATALOG[cid]["kind"] != "minion":
                        continue
                    actions = ACTIONS[f"Buy({i})"], ACTIONS[f"Buy({i+1})"]
                    tensors = obs(game(state), seat)
                    if not all(tensors[-1][action] for action in actions):
                        continue
                    counts["legal_duplicate_pairs"] += 1
                    if same_observed_result(state, seat, *actions):
                        counts["same_immediate_observation"] += 1
                        samples.append((row["seed"], row["turn"], CATALOG[cid]["id"], i, tensors, actions))
    return counts, samples


@torch.inference_mode()
def score(model, head, samples):
    rows = []
    for start in range(0, len(samples), 128):
        work = samples[start:start+128]
        batch = tuple(torch.from_numpy(np.stack(field)) for field in zip(*(sample[4] for sample in work), strict=True))
        output = model(*batch)
        scores = head.apply(output, *batch).logits
        p = (scores/2).softmax(1)
        for j, (seed, turn, card, slot, _, (a, b)) in enumerate(work):
            delta = float(scores[j, a]-scores[j, b])
            actual = int(scores[j].argmax())
            rows.append(dict(seed=seed, turn=turn, card_id=card, slots=[slot, slot+1],
                             signed_gap=delta, first=float(p[j,a]), second=float(p[j,b]),
                             combined=float(p[j,a]+p[j,b]), chosen=actual in (a,b)))
    return rows


def main(args):
    torch.set_num_threads(4)
    endpoint = json.loads(args.endpoint.read_bytes())
    with args.policy.open("rb") as reader:
        assert file_digest(reader, "sha256").hexdigest() == endpoint["policy_sha256"]
    artifact = torch.load(args.policy, map_location="cpu", weights_only=True)
    width = artifact["policy"]["economy_boundary_width"]
    assert width == 2 and artifact["iteration"] == endpoint["iteration"]
    model = EntityPolicy(**MODEL).eval()
    model.load_state_dict(artifact["model"], strict=True)
    head = SmoothEconomyBoundary(load_head(model, artifact["policy"]), width)
    counts, cases = scan(args.snapshots)
    rows = score(model, head, cases)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["turn"]].append(row)
    summary = {
        turn: dict(n=len(items), median_abs_gap=median(abs(row["signed_gap"]) for row in items),
                   median_combined_probability=median(row["combined"] for row in items),
                   prefer_earlier=sum(row["signed_gap"]>0 for row in items), chosen=sum(row["chosen"] for row in items))
        for turn, items in grouped.items()
    }
    result = dict(iteration=artifact["iteration"], scope="same immediate observed state and legal actions",
                  counts=counts, turns=summary, cases=rows)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(dict(counts=counts, turns=summary)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("policy", "endpoint", "snapshots", "output"):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
