"""Compare two saved full_games builds, with identical seeds in each A/B pair."""
import argparse
import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from baseline import ROOT, measure
from phases import action_stats, validate


def pin_runner(cpu):
    """Limit this process and the benchmark children, never other applications."""
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        if not 0 <= cpu < 8 * ctypes.sizeof(ctypes.c_size_t):
            raise ValueError("CPU outside this Windows processor group")
        if not kernel.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << cpu)):
            raise ctypes.WinError(ctypes.get_last_error())
    elif hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    else:
        raise RuntimeError("No affinity support on this platform")


def compare(folder, programs, holdout, timed, count):
    folder.mkdir()
    reference = None
    samples = []
    for i in range(count):
        order = list(programs)
        if i % 2:
            order.reverse()
        batch = {}
        for key in order:
            detail = {} if timed else None
            elapsed, rows = measure(programs[key], folder, f"{i:02}-{key}",
                                    phases=detail, holdout=holdout)
            if reference is not None and rows != reference:
                raise ValueError(f"Outcomes changed at {folder}/{i:02}-{key}")
            reference = rows
            if timed:
                validate(detail, elapsed)
            batch[key] = dict(timed=elapsed, phases=detail)
        samples.append(batch)
    (folder / "samples.json").write_text(json.dumps(samples, indent=2))
    ratios = [p["before"]["timed"] / p["after"]["timed"] for p in samples]
    report = dict(outcomes=hashlib.sha256(reference).hexdigest(),
                  ms_per_game={k: median(p[k]["timed"] for p in samples) / 1e8
                               for k in programs},
                  median_throughput_change_pct=100 * (median(ratios) - 1),
                  faster_pairs=sum(r > 1 for r in ratios), pairs=count)
    if timed:
        report["actions"] = {k: action_stats([p[k] for p in samples]) for k in programs}
        report["apply_ms_per_game"] = {
            k: median(p[k]["phases"]["Apply"]["ns"] for p in samples) / 1e8
            for k in programs}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--timed", action="store_true", help="Both builds use phase-timing")
    parser.add_argument("--cpu", type=int, help="Bind this run to a logical CPU")
    args = parser.parse_args()
    if args.cpu is not None:
        pin_runner(args.cpu)
    programs = {k: getattr(args, k).resolve(strict=True) for k in ("before", "after")}
    folder = ROOT / "runs/cpu" / datetime.now(timezone.utc).strftime("compare-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    hashes = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in programs.items()}
    report = dict(binary_sha256=hashes, cpu=platform.processor(), platform=platform.platform(),
                  logical_cpu=args.cpu, instrumented=args.timed)
    for panel, holdout in (("original", False), ("holdout", True)):
        result = compare(folder / panel, programs, holdout, args.timed, 6 if args.timed else 12)
        report[panel] = result
        print(panel, {k: v for k, v in result.items() if k != "actions"}, flush=True)
    (folder / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
