"""Validate identical PPO results and summarize warmed wall time."""

import argparse
from pathlib import Path
from statistics import mean

from evaluate_v13 import read


def timing(record):
    warm = record["rounds"][1:]
    assert warm
    sample = sum(row["sampling_seconds"] for row in warm)
    update = sum(row["update_seconds"] for row in warm)
    decisions = sum(row["sampling"]["decisions"] for row in warm)
    games = sum(row["sampling"]["terminal_events"] for row in warm)
    return dict(mode=record["execution"]["mode"], sample_seconds=sample / len(warm),
                update_seconds=update / len(warm), combined_seconds=(sample + update) / len(warm),
                decisions_per_second=decisions / (sample + update),
                games_per_second=games / (sample + update),
                sampling_decisions_per_second=decisions / sample,
                forward_readback_seconds=mean(row["sampling"]["profile_seconds"]["forward_readback"] for row in warm),
                peak_gib=max(row["gpu_peak_bytes"] for row in warm) / (1024 ** 3))


def compare(reference, candidate):
    assert reference["checkpoint_sha256"] == candidate["checkpoint_sha256"]
    assert reference["iteration"] == candidate["iteration"] == 5513
    assert reference["gpu"] == candidate["gpu"] == "NVIDIA H100 NVL"
    assert min(reference["gpu_memory"], candidate["gpu_memory"]) >= 90 * 1024 ** 3
    a, b = timing(reference), timing(candidate)
    sampling = ("rollout_sha256", "terminal_events", "decisions", "reward_sum", "seed_range", "turn_limit_replacements")
    per_batch = [
        dict(rollouts=all(left["sampling"][key] == right["sampling"][key] for key in sampling),
             rng=all(left[key] == right[key] for key in ("torch_rng", "cuda_rng")),
             updates=all(left["update"][key] == right["update"][key] for key in
                         ("updated_decisions", "optimizer_steps", "before", "after")))
        for left, right in zip(reference["rounds"], candidate["rounds"], strict=True)
    ]
    weights = reference["weight_digest"] == candidate["weight_digest"]
    optimizer = reference["optimizer_digest"] == candidate["optimizer_digest"]
    return dict(reference=a, candidate=b, exact=weights and optimizer and all(all(row.values()) for row in per_batch),
                weights=weights, optimizer=optimizer, per_batch=per_batch,
                throughput_change=b["decisions_per_second"] / a["decisions_per_second"] - 1)


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("reference", "candidate"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(read(args.reference), read(args.candidate)), indent=2))
