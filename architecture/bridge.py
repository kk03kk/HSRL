"""Replay through each Python extension in a fresh process on one allocated CPU."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def replay(path, start, verify):
    import taverngym as tg
    from taverngym._core import BcArena

    rows = [json.loads(x) for x in Path(path).read_text().splitlines()[start : start + 16]]
    games = [r["game"] for r in rows]
    arena = BcArena([g["seed"] for g in games], rows[0]["field"] == "mixed", 1)
    obs = step = 0
    checksum = hashlib.sha256()
    for tick in range(4096):
        t = time.perf_counter_ns()
        batch = arena.observe()
        elapsed = time.perf_counter_ns() - t
        if not batch[0]:
            break
        obs += elapsed
        if verify:
            for buf in batch:
                checksum.update(buf)
        actions = [rows[i]["actions"][tick] for i in memoryview(batch[0]).cast("I")]
        t = time.perf_counter_ns()
        arena.step(actions)
        step += time.perf_counter_ns() - t
    if json.loads(arena.results()) != games:
        raise ValueError("terminal mismatch")
    print(
        json.dumps(
            {
                "engine": tg.build_info()["source_hash"],
                "offset": start,
                "checks": checksum.hexdigest(),
                "observe_ns": obs,
                "step_ns": step,
                "choices": sum(g["decisions"] for g in games),
            }
        )
    )


def compare():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for index, panel in enumerate(sys.argv[3:]):
        for batch in [-1, *range(12)]:
            pair = []
            for k in (batch % 2, 1 - batch % 2):
                cmd = [
                    sys.executable,
                    __file__,
                    "--worker",
                    panel,
                    str(max(0, batch) * 16),
                    str(batch),
                ]
                env = dict(
                    os.environ,
                    PYTHONPATH=str(Path(sys.argv[1 + k]).resolve()),
                    PYTHONDONTWRITEBYTECODE="1",
                )
                row = json.loads(subprocess.check_output(cmd, env=env))
                row.update(panel=index, variant=k, warm=batch < 0)
                pair.append(row)
                print(json.dumps(row), flush=True)
            if pair[0]["choices"] != pair[1]["choices"] or pair[0]["checks"] != pair[1]["checks"]:
                raise ValueError("bridge mismatch")


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        replay(
            sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) < 0 or os.getenv("VERIFY_ALL") == "1"
        )
    else:
        compare()
