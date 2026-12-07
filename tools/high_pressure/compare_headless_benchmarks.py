"""Validate identical PPO results and summarize warmed wall time."""

import argparse
import json
from pathlib import Path
from statistics import mean


def timing(record):
    warm = record["rounds"][1:]
    assert warm
    sample = sum(row["sampling_seconds"] for row in warm)
    update = sum(row["update_seconds"] for row in warm)
    save = sum(row.get("checkpoint_seconds", 0.0) for row in warm)
    elapsed = sample + update + save
    decisions = sum(row["sampling"]["decisions"] for row in warm)
    games = sum(row["sampling"]["terminal_events"] for row in warm)
    return dict(mode=record["execution"]["mode"], sample_seconds=sample / len(warm),
                update_seconds=update / len(warm), checkpoint_seconds=save / len(warm),
                combined_seconds=elapsed / len(warm),
                decisions_per_second=decisions / elapsed, games_per_second=games / elapsed,
                sampling_decisions_per_second=decisions / sample,
                forward_readback_seconds=mean(row["sampling"]["profile_seconds"]["forward_readback"] for row in warm),
                peak_gib=max(row["gpu_peak_bytes"] for row in warm) / (1024 ** 3))


def compare(reference, candidate):
    assert reference["checkpoint_sha256"] == candidate["checkpoint_sha256"]
    assert reference["iteration"] == candidate["iteration"]
    assert reference["gpu"] == candidate["gpu"] == "NVIDIA H100 NVL"
    assert min(reference["gpu_memory"], candidate["gpu_memory"]) >= 90 * 1024 ** 3
    a, b = timing(reference), timing(candidate)
    assert bool(a["checkpoint_seconds"]) == bool(b["checkpoint_seconds"]), "Checkpoint I/O settings differ"
    restart = None
    if "scratch_resume_verified" in reference or "scratch_resume_verified" in candidate:
        restart = bool(reference.get("scratch_resume_verified") and candidate.get("scratch_resume_verified"))
        if a["checkpoint_seconds"]:
            assert restart, "Timed checkpoints failed the paired reload check"
    sampling = ("rollout_sha256", "terminal_events", "decisions", "reward_sum", "seed_range", "turn_limit_replacements")
    per_batch = [
        dict(rollouts=all(left["sampling"][key] == right["sampling"][key] for key in sampling)
                      and left["sampling"]["fields"] == right["sampling"]["fields"],
             rng=all(left[key] == right[key] for key in ("torch_rng", "cuda_rng")),
             updates=all(left["update"][key] == right["update"][key] for key in
                         ("updated_decisions", "optimizer_steps", "before", "after"))
                     and all(left["update"].get(key) == right["update"].get(key)
                             for key in ("loss", "lr", "entropy", "clip_fraction", "max_grad_norm", "stop")))
        for left, right in zip(reference["rounds"], candidate["rounds"], strict=True)
    ]
    weights = reference["weight_digest"] == candidate["weight_digest"]
    optimizer = reference["optimizer_digest"] == candidate["optimizer_digest"]
    return dict(reference=a, candidate=b, exact=weights and optimizer and all(all(row.values()) for row in per_batch),
                weights=weights, optimizer=optimizer, scratch_resume_verified=restart, per_batch=per_batch,
                throughput_change=b["decisions_per_second"] / a["decisions_per_second"] - 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("reference", "candidate"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    result = compare(json.loads(args.reference.read_bytes()), json.loads(args.candidate.read_bytes()))
    print(json.dumps(result, indent=2))
