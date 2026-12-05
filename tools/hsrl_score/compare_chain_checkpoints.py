"""Measure policy drift on shared, independently verified action chains."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

import torch
from taverngym.ppo_train import make_model

from audit_chain_cases import END, step, strict_gain
from fit_chain_student import batch_for, digest, forward, rows
from unified_economy import load_head
from unified_economy_data import game, obs


def replay(state, seat, moves):
    engine = game(state)
    for move in moves:
        state = step(engine, seat, move)
        assert state is not None
    return state


def scan(research, shards):
    examples = []
    for shard in shards:
        for row in rows(research / f"findings-{shard}.jsonl.gz"):
            if not row["verified"] or row["bad"][0] == row["good"][0]:
                continue
            seat, state = row["seat"], row["state"]
            bad = replay(state, seat, row["bad"])
            good = replay(state, seat, row["good"])
            assert strict_gain(bad, good, seat)
            examples.append((row, bad, good))
    assert len(examples) >= 20
    return examples


def equivalent(left, right, seat):
    def normalize(state):
        comparable = {k: v for k, v in state.items() if k != "log"}
        own = comparable["players"][seat]
        comparable["players"] = list(comparable["players"])
        comparable["players"][seat] = dict(own, counters=sorted(own["counters"]))
        return comparable

    return normalize(left) == normalize(right)


def classify_control(state, verified, seat):
    if equivalent(state, verified, seat):
        return "equivalent"
    if strict_gain(verified, state, seat):
        return "verified_better"
    if strict_gain(state, verified, seat):
        return "verified_worse"
    return "unclassified"


@torch.inference_mode()
def evaluate(bundle_path, receipt_path, examples, *, controls=False):
    receipt = json.loads(receipt_path.read_bytes())
    assert receipt["policy_sha256"] == digest(bundle_path)
    model_data = torch.load(bundle_path, map_location="cpu", weights_only=True)
    assert receipt["iteration"] == model_data["iteration"]
    model = make_model(model_data["model"], 128)
    head = load_head(model, model_data["policy"])
    width = model_data["policy"].get("economy_boundary_width")
    if width is not None:
        from smooth_economy_boundary import SmoothEconomyBoundary

        assert receipt["config"]["branch"]["economy_boundary_width"] == width
        head = SmoothEconomyBoundary(head, width)
    outputs = []
    active = [(i, game(row["state"]), []) for i, (row, _, _) in enumerate(examples)]
    initial = {}
    for _ in range(101):
        states = [obs(engine, examples[i][0]["seat"]) for i, engine, _ in active]
        raw, guided = forward(model, head, batch_for(states))
        chosen = guided.argmax(1).tolist()
        probabilities = torch.stack([(raw / 2).softmax(1), (guided / 2).softmax(1)]).cpu()
        pending = []
        for j, ((i, engine, moves), action) in enumerate(zip(active, chosen, strict=True)):
            row, original, improved = examples[i]
            assert states[j][-1][action]
            if not moves:
                a, b = row["bad"][0], row["good"][0]
                initial[i] = {
                    "bad_p": float(probabilities[1, j, a]),
                    "good_p": float(probabilities[1, j, b]),
                    "good_raw_p": float(probabilities[0, j, b]),
                }
            if action == END:
                state = json.loads(engine.state_json())
                if controls:
                    outcome = classify_control(state, improved, row["seat"])
                elif state == improved or strict_gain(original, state, row["seat"]):
                    outcome = "verified_better"
                elif moves == row["bad"]:
                    outcome = "same_error"
                else:
                    outcome = "other_outcome"
                outputs.append(dict(index=i, seed=row["seed"], turn=row["turn"], outcome=outcome,
                                    moves=moves, **initial[i]))
            else:
                engine.step(row["seat"], action)
                pending.append((i, engine, moves + [action]))
        active = pending
        if not active:
            break
    assert not active and len(outputs) == len(examples)
    return sorted(outputs, key=lambda row: row["index"])


def main(args):
    torch.set_num_threads(4)
    examples = scan(args.research, args.shards)
    left = evaluate(args.before, args.before_receipt, examples, controls=args.controls)
    right = evaluate(args.after, args.after_receipt, examples, controls=args.controls)
    probabilities = defaultdict(dict)
    counts = {}
    for name, results in (("before", left), ("after", right)):
        counts[name] = Counter(row["outcome"] for row in results)
        for key in ("bad_p", "good_p", "good_raw_p"):
            probabilities[name][key] = median(row[key] for row in results)
    result = dict(cases=len(examples), outcome=counts, median_probability=probabilities,
                  pairs=[dict(before=a, after=b) for a, b in zip(left, right, strict=True)])
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps({k:v for k,v in result.items() if k != "pairs"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("research", "before", "before-receipt", "after", "after-receipt", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--shards", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--controls", action="store_true")
    main(parser.parse_args())
