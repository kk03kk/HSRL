"""Summarize a completed parent/endpoint V3.0 panel and its training records."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from compare_v3_segments import coverage, difference, ranks, training_summary


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(stage):
    folder = stage / "next-panel"
    paired_path = folder / "paired.json"
    scored = read(paired_path)
    reference = read(stage / "continuation.json")
    endpoint = read(stage / "endpoint.json")
    parents, candidates = (ranks(folder / label) for label in ("parent", "endpoint"))
    seeds = read(folder / "seeds.json")
    if [row[0] for row in parents] != seeds or any(
        old[:3] != new[:3] for old, new in zip(parents, candidates, strict=True)
    ):
        raise ValueError("Different seed, seat or lobby in paired ledger")
    output = {}
    metrics = {
        "first": [1, 0, 0, 0, 0, 0, 0, 0],
        "top4": [1, 1, 1, 1, 0, 0, 0, 0],
        "bottom2": [0, 0, 0, 0, 0, 0, 1, 1],
    }
    for group, mech in [("all", None), ("mech", True), ("no_mech", False)]:
        ledger = [
            [r for r in panel if mech is None or bool(r[2] & 16) == mech]
            for panel in (parents, candidates)
        ]
        old, new = ledger
        old_summary, new_summary = (scored[group][key] for key in ("parent", "endpoint"))
        if len(old) != old_summary["n"] or len(new) != new_summary["n"]:
            raise ValueError(f"Scored {group} group disagrees with rank ledger")
        matched = min(sum(s["routes"]["wins"].values()) for s in (old_summary, new_summary))
        intervals = {key: difference(old, new, values) for key, values in metrics.items()}
        for key, result in intervals.items():
            if abs(result["delta"] - (new_summary[key] - old_summary[key])) > 1e-9:
                raise ValueError(f"{key} disagrees with scored result")
        output[group] = {
            "n": len(old), "score": scored[group]["paired"],
            "paired_rate_change": intervals,
            "champion_coverage": {
                "parent": coverage(old_summary, matched),
                "endpoint": coverage(new_summary, matched),
            },
        }
    execution = training_summary(stage)
    first = reference["iteration"]
    last = endpoint["iteration"]
    if first + execution["complete_batches"] != last:
        raise ValueError("Incomplete training sequence")
    rows = [read(stage / "training" / f"iteration-{i}.json") for i in range(first + 1, last + 1)]
    decisions = sum(r["sampling"]["decisions"] for r in rows)
    kls = [r["optimization"]["after"]["kl"] for r in rows]
    execution.update(
        decisions=decisions,
        timed_batch_decisions_per_second=(
            decisions / execution["games"] * execution["timed_batch_games_per_second"]
        ),
        stops=dict(Counter(r["optimization"]["stop"] for r in rows)),
        mean_kl=mean(kls), max_kl=max(kls),
    )
    return {
        "parent": first, "endpoint": last, "training": execution, "groups": output,
        "paired_sha256": digest(paired_path), "seed_manifest": digest(folder / "seeds.json"),
        "parent_policy_sha256": reference["policy_sha256"],
        "endpoint_policy_sha256": endpoint["policy_sha256"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.stage), indent=2))
