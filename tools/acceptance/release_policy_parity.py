"""Compare the same 32 native observations and all legal policy scores across hosts."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch
from taverngym.entity_policy import EntityPolicy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from migrate_public_observation import probes
from release_policy import digest, engine_contract, read, write


def sample(bundle):
    contract = read(bundle / "qualification.json")
    if any(contract[key] != value for key, value in engine_contract().items()):
        raise ValueError("Release wheel and qualification differ")
    samples = probes()
    inputs = [torch.from_numpy(np.stack(col)) for col in zip(*samples, strict=True)]
    result = {"engine": contract["engine"], "inputs": [], "models": {}}
    for features, cards, legal in samples:
        payload = features.tobytes() + cards.tobytes() + legal.tobytes()
        result["inputs"].append(hashlib.sha256(payload).hexdigest())
    with torch.inference_mode():
        for label, spec in contract["roster"].items():
            path = bundle / (label + ".pt")
            if digest(path) != spec["sha256"]:
                raise ValueError(f"Different checkpoint for {label}")
            model = EntityPolicy(**spec["model"]).eval()
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            logits = model(*inputs).logits
            scores = [row[mask].tolist() for row, mask in zip(logits, inputs[2], strict=True)]
            if not all(np.isfinite(row).all() for row in scores):
                raise ValueError(f"Nonfinite legal score in {label}")
            result["models"][label] = dict(sha256=spec["sha256"], legal_scores=scores,
                                           actions=logits.masked_fill(~inputs[2], -torch.inf).argmax(1).tolist())
    return result


def compare(actual, reference):
    if (actual["inputs"] != reference["inputs"] or actual["engine"] != reference["engine"]
            or actual["models"].keys() != reference["models"].keys()):
        raise ValueError("Different native inputs, engine or release roster")
    report = {}
    for label, model in actual["models"].items():
        base = reference["models"][label]
        if model["sha256"] != base["sha256"] or model["actions"] != base["actions"]:
            raise ValueError(f"Checkpoint or greedy actions differ for {label}")
        maximum = max(float(np.max(np.abs(np.array(a) - np.array(b))))
                      for a, b in zip(model["legal_scores"], base["legal_scores"], strict=True))
        if maximum > 2e-4:
            raise ValueError(f"Legal scores differ for {label}: {maximum}")
        report[label] = dict(same_actions=len(model["actions"]), max_abs_legal_logit_difference=maximum)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    actual = sample(args.bundle)
    if args.reference is not None:
        actual["cross_platform"] = compare(actual, read(args.reference))
        print(actual["cross_platform"])
    write(args.output, actual)
