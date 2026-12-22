"""Compare time to finish 96 games, including process start and result validation."""

import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

cores = {}
for cpu in sorted(os.sched_getaffinity(0)):
    siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    cores.setdefault(siblings.read_text().strip(), cpu)
cpus = list(cores.values())[:4]
if len(cpus) < 4:
    raise SystemExit("Need four physical cores")
binary = sys.argv[1]


def run(panel, offset, mode):
    parts, threads = {"one": (1, 1), "shared": (1, 4), "shards": (4, 1)}[mode]
    n = 96 // parts
    procs = []
    t = perf_counter_ns()
    for i in range(parts):
        mask = [cpus[i]] if parts == 4 else cpus[:threads]
        cmd = [
            "taskset",
            "-c",
            ",".join(map(str, mask)),
            binary,
            panel,
            str(offset + i * n),
            str(n),
            str(threads),
            "time",
        ]
        procs.append(
            subprocess.Popen(cmd, stdout=subprocess.PIPE, env=dict(os.environ, ROLLOUT="both"))
        )
    data = [json.loads(proc.communicate()[0]) for proc in procs]
    elapsed = perf_counter_ns() - t
    if any(proc.returncode for proc in procs):
        raise RuntimeError("worker failed")
    return elapsed, sum(r["choices"] for r in data)


for panel_id, panel in enumerate(sys.argv[2:]):
    variants = ["one", "shared", "shards"]
    for i in range(-1, 6):
        results = []
        for mode in variants[i % 3 :] + variants[: i % 3]:
            offset = (i % 2) * 96
            elapsed, choices = run(panel, offset, mode)
            results.append(choices)
            if i >= 0:
                print(
                    json.dumps(
                        {
                            "panel": panel_id,
                            "round": i,
                            "kind": mode,
                            "choices": choices,
                            "elapsed": elapsed,
                        }
                    ),
                    flush=True,
                )
        if len(set(results)) != 1:
            raise ValueError("decision counts differ")
