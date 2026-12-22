"""Paired comparisons of two already built replay binaries, excluding inference."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from measure import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("panels", nargs="+", type=Path)
    p.add_argument("--perf", action="store_true")
    args = p.parse_args()
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, [min(os.sched_getaffinity(0))])
    args.out.mkdir(exist_ok=False)
    bins = [args.before, args.after]
    (args.out / "meta.json").write_text(json.dumps([digest(b) for b in bins + args.panels]))
    with (args.out / "samples.jsonl").open("x") as f:
        for i, panel in enumerate(args.panels):

            def run(k, start, n, mode="time", events="", *, panel=panel, i=i):
                cmd = [str(bins[k].resolve()), str(panel), str(start), str(n), "1", mode]
                if events:
                    file = args.out / f"{i}-{k}-{start}-{events.split(',')[0]}.csv"
                    cmd = [
                        "perf",
                        "stat",
                        "--no-big-num",
                        "-x,",
                        "-o",
                        str(file),
                        "-e",
                        events,
                        "--",
                    ] + cmd
                r = json.loads(subprocess.check_output(cmd, env=dict(os.environ, ROLLOUT="both")))
                r.update(panel=i, offset=start, kind=["before", "after"][k])
                return r

            a, b = [run(k, 0, 192, "verify") for k in range(2)]
            if any(a[key] != b[key] for key in ["actions", "choices", "checks"]):
                raise ValueError("replay mismatch")
            (args.out / f"verified-{i}.json").write_text(json.dumps(a))
            for x in range(12):
                for k in (x % 2, 1 - x % 2):
                    print(json.dumps(run(k, x * 16, 16)), file=f, flush=True)
            if args.perf:
                for x in range(4):
                    for k in (x % 2, 1 - x % 2):
                        for events in (
                            "cycles,instructions,branches,branch-misses",
                            "L1-dcache-loads,L1-dcache-load-misses",
                            "cache-references,cache-misses",
                        ):
                            run(k, x * 48, 48, events=events)


if __name__ == "__main__":
    main()
