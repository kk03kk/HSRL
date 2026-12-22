"""Predeclared fixed-work replay experiment. Run within the allocated CPU set."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("panels", nargs="+", type=Path)
    p.add_argument("--perf", action="store_true")
    p.add_argument("--scale", action="store_true")
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False)
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    cores = {}
    for cpu in affinity:
        key = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        cores.setdefault(key.read_text().strip(), cpu)
    physical = list(cores.values())
    meta = {
        "binary": digest(args.binary),
        "inputs": [digest(f) for f in args.panels],
        "affinity": affinity,
        "physical": physical,
    }
    if args.reference:
        meta["reference"] = digest(args.reference)
    (args.out / "meta.json").write_text(json.dumps(meta))
    output = (args.out / "samples.jsonl").open("x")
    for panel, path in enumerate(args.panels):

        def run(kind, offset, n, threads=1, mode="time", events=None, *, path=path, panel=panel):
            binary = args.reference if kind == "old" else args.binary
            cmd = [str(binary.resolve()), str(path), str(offset), str(n), str(threads), mode]
            if physical:
                cpu_set = physical if threads <= len(physical) else affinity
                os.sched_setaffinity(0, cpu_set[:threads])
            if events:
                file = args.out / f"pmu-{panel}-{offset}-{kind}-{events[0]}.csv"
                cmd = [
                    "perf",
                    "stat",
                    "--no-big-num",
                    "-x,",
                    "-o",
                    str(file),
                    "-e",
                    ",".join(events),
                    "--",
                ] + cmd
            start = time.perf_counter_ns()
            res = json.loads(
                subprocess.check_output(
                    cmd, env=dict(os.environ, ROLLOUT="base" if kind == "old" else kind)
                )
            )
            res.update(
                wall_ns=time.perf_counter_ns() - start,
                kind=kind,
                panel=panel,
                offset=offset,
                n=n,
                threads=threads,
            )
            return res

        variants = ["base", "pack", "reuse", "both"]
        if args.reference:
            variants.append("old")

        def check(res):
            return res["checks"], res["actions"], res["choices"]

        ref = check(run("base", 0, 192, mode="verify"))
        for kind in variants[1:]:
            if check(run(kind, 0, 192, mode="verify")) != ref:
                raise ValueError("observation or action mismatch: " + kind)
        (args.out / f"verified-{panel}.json").write_text(json.dumps(ref))
        for kind in variants:
            run(kind, 0, 16)
        for i in range(12):
            order = variants[i % len(variants) :] + variants[: i % len(variants)]
            for kind in order:
                print(json.dumps(run(kind, i * 16, 16)), file=output, flush=True)
        if args.scale:
            levels = [k for k in (1, 2, 4, 8, 16) if k <= len(affinity)]
            for k in levels:
                if check(run("both", 0, 192, k, "verify")) != ref:
                    raise ValueError(f"parallel mismatch {k}")
            for i in range(6):
                for k in levels if i % 2 == 0 else levels[::-1]:
                    print(json.dumps(run("both", (i % 2) * 96, 96, k)), file=output, flush=True)
        if args.perf:
            for i in range(4):
                for kind in variants[:4] if i % 2 == 0 else variants[:4][::-1]:
                    for group in (
                        ["cycles", "instructions", "branches", "branch-misses"],
                        [
                            "L1-dcache-loads",
                            "L1-dcache-load-misses",
                            "cache-references",
                            "cache-misses",
                        ],
                    ):
                        run(kind, i * 48, 48, events=group)
    output.close()


if __name__ == "__main__":
    main()
