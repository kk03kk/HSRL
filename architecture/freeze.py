"""Record greedy decisions from an existing qualified local policy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import taverngym as tg
import torch
from taverngym._core import BcArena
from taverngym.entity_policy import EntityPolicy


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("name")
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("field", choices=["original", "mixed"])
    args = parser.parse_args()
    spec = json.loads((args.bundle / "desktop-roster.json").read_bytes())["roster"][args.name]
    weights = args.bundle / (args.name + ".pt")
    if hashlib.sha256(weights.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("weight mismatch")
    info = tg.build_info()
    if info["source_hash"] != spec["engine"]:
        raise ValueError(info)
    torch.set_num_threads(4)
    policy = EntityPolicy(**spec["model"]).eval()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if (
        state["policy"] != spec["policy_lineage"]
        or state["iteration"] != spec["iteration"]
        or state["meta"]["source"] != spec["training_engine"]
    ):
        raise ValueError("policy metadata mismatch")
    for key in ("static_cards", "rule_cards"):
        if not torch.equal(state["model"][key], getattr(policy, key)):
            raise ValueError("card features mismatch")
    policy.load_state_dict(state["model"], strict=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    policy.to(device)
    print(info, spec["sha256"], torch.__version__, flush=True)
    with args.output.open("x", encoding="utf8") as out:
        for start in range(0, args.count, 48):
            seeds = [args.seed + i for i in range(start, min(start + 48, args.count))]
            arena = BcArena(seeds, args.field == "mixed", 2)
            histories = [[] for _ in seeds]
            while True:
                slots, floats, cards, legal = arena.observe()
                ids = np.frombuffer(slots, "<u4")
                if not len(ids):
                    break
                f, c, mask = [
                    torch.from_numpy(np.frombuffer(buf, dtype).reshape(len(ids), -1).copy())
                    for buf, dtype in [(floats, "<f4"), (cards, "<i4"), (legal, "u1")]
                ]
                logits = policy(f.to(device), c.to(device), mask.to(device)).logits.cpu()
                chosen = logits.argmax(1)
                if not mask[torch.arange(len(ids)), chosen].all():
                    raise ValueError("illegal policy output")
                for i, action in zip(ids, chosen.tolist()):
                    histories[i].append(action)
                arena.step(chosen.tolist())
            for seed, game, actions in zip(
                seeds, json.loads(arena.results()), histories, strict=True
            ):
                assert game["seed"] == seed and game["actions"] == len(actions)
                print(
                    json.dumps(
                        {
                            "field": args.field,
                            "game": game,
                            "actions": actions,
                            "policy": spec["sha256"],
                            "engine": spec["engine"],
                        }
                    ),
                    file=out,
                )
            out.flush()
            print("completed", start + len(seeds), flush=True)


if __name__ == "__main__":
    main()
