"""Run three uninterrupted, fixed-recipe windows inside one full-H100 allocation."""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_segment(seg, start, entry):
    end = read(seg / "endpoint.json")
    assert start <= end["from_iteration"] < end["iteration"]
    assert end["config"] == entry["configuration"]
    assert end["next_game_seed"] == end["config"]["first_seed"] + end["iteration"] * end["config"]["games"]
    assert end["checkpoint_sha256"] == digest(seg / "training/latest.pt")
    assert end["policy_sha256"] == digest(seg / "final-policy.pt")
    return end


def run_campaign(work, deadline):
    plan = read(work / "37.2-v3-nine-hour.json")
    entry = read(work / "seg1/resume-entry.json")
    assert plan["segments"] == 3 and plan["window_seconds"] == 10800
    start = entry["iteration"]
    source_hash = entry["checkpoint_sha256"]
    for n in range(1, 4):
        seg = work / f"seg{n}"
        subprocess.run(["sha256sum", "--quiet", "-c", "inputs.sha256"], cwd=seg, check=True)
        if not (seg / "endpoint.json").exists():
            latest = seg / "training/latest.pt"
            if n > 1 and not latest.exists():
                # The trainer saves by atomic replacement; the previous segment keeps its inode.
                os.link(work / f"seg{n - 1}/training/latest.pt", latest)
            reports = sorted((seg / "training").glob("iteration-*.json"))
            spent = 0.0
            if reports:
                rows = sorted((read(f) for f in reports), key=lambda r: r["iteration"])
                assert [r["iteration"] for r in rows] == list(range(start + 1, start + 1 + len(rows)))
                # Resolve interrupted saves before extending a segment on a subsequent invocation.
                import torch
                state = torch.load(latest, map_location="cpu", weights_only=False)
                assert state["iteration"] == rows[-1]["iteration"] and state["meta"] == entry["configuration"]
                del state
                spent = sum(sum(r["sampling"][k] for k in ("rollout_seconds", "update_seconds", "checkpoint_seconds"))
                            for r in rows)
            elif digest(latest) != source_hash:
                raise RuntimeError(f"Unexpected starting checkpoint in {seg}")
            remaining = plan["window_seconds"] - spent
            if deadline - time.time() < remaining:
                raise RuntimeError(f"Allocation has insufficient time for segment {n}")
            # Fresh windows start their own clock after model loading in train_v13.
            until = deadline if not reports else time.time() + remaining
            subprocess.run([os.sys.executable, str(seg / "train_v13.py"), "train", str(seg),
                            "--release", str(seg / "release.json"), "--execution", plan["execution"],
                            "--deadline", str(int(until))], check=True)
        end = verify_segment(seg, start, entry)
        start, source_hash = end["iteration"], end["checkpoint_sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    args = parser.parse_args()
    run_campaign(args.work.resolve(), args.deadline)
