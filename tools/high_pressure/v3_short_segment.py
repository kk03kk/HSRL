"""Run one sealed V3.0 stage in its own three-hour Slurm allocation."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from v3_nine_hour import digest, read, verify_segment


def run(work, index, deadline):
    plan = read(work / "37.2-v3-nine-hour.json")
    entry = read(work / "seg1/resume-entry.json")
    start, checksum = entry["iteration"], entry["checkpoint_sha256"]
    assert start == plan["parent_iteration"] == 8941
    for prior in range(1, index):
        end = verify_segment(work / f"seg{prior}", start, entry)
        start, checksum = end["iteration"], end["checkpoint_sha256"]
    seg = work / f"seg{index}"
    if (seg / "endpoint.json").exists():
        verify_segment(seg, start, entry)
        return
    if any((seg / "training").glob("iteration-*.json")):
        raise RuntimeError("Partial stage exists; reconcile its completed time before resuming")
    latest = seg / "training/latest.pt"
    if index > 1 and not latest.exists():
        os.link(work / f"seg{index-1}/training/latest.pt", latest)
    if digest(latest) != checksum:
        raise ValueError("Stage input differs from the preceding full checkpoint")
    if deadline - time.time() < plan["window_seconds"] - 180:
        raise RuntimeError("Expected a fresh three-hour allocation")
    subprocess.run([sys.executable, str(seg / "train_v13.py"), "train", str(seg),
                    "--release", str(seg / "release.json"), "--execution", plan["execution"],
                    "--deadline", str(deadline)], check=True)
    end = verify_segment(seg, start, entry)
    assert end["from_iteration"] == start


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("stage", type=int, choices=(1, 2, 3))
    parser.add_argument("deadline", type=int)
    args = parser.parse_args()
    run(args.work.resolve(), args.stage, args.deadline)
