"""Capture and compare deterministic complete legacy-arena observation traces."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import taverngym as tg
from taverngym._core import BcArena

from score import publish, read


def trace(mixed):
    seeds = list(range(3722587440000040000 + 128 * mixed, 3722587440000040128 + 128 * mixed))
    arena = BcArena(seeds, mixed, 8)
    digest = sha256()
    actions = 0
    for _ in range(20000):
        obs = arena.observe()
        if not obs[0]:
            rows = json.loads(arena.results())
            assert [r["seed"] for r in rows] == seeds
            return dict(games=len(rows), actions=actions, trace_sha256=digest.hexdigest(), results=rows)
        labels = arena.teacher_targets()
        chosen = np.frombuffer(labels, "<u2").reshape(-1, 3)[:, 0]
        mask = np.frombuffer(obs[3], "u1").reshape(len(chosen), tg.N_ACTIONS)
        assert mask[np.arange(len(chosen)), chosen].all()
        for block in (*obs, labels):
            digest.update(len(block).to_bytes(8, "little"))
            digest.update(block)
        arena.step(chosen.tolist())
        actions += len(chosen)
    raise RuntimeError("Legacy arena trace exceeded its guard")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine")
    ap.add_argument("out", type=Path)
    ap.add_argument("--reference", type=Path)
    a = ap.parse_args()
    assert tg.build_info()["source_hash"] == a.engine
    fields = {name: trace(mixed) for name, mixed in (("original", False), ("mixed", True))}
    if a.reference:
        before = read(a.reference)
        assert before["engine"] == "607cc8252519601f" and before["fields"] == fields
        publish(a.out, dict(engine=a.engine, previous_engine=before["engine"], identical_trajectory=True,
                            games=sum(v["games"] for v in fields.values()),
                            actions=sum(v["actions"] for v in fields.values()),
                            trace_sha256={k: v["trace_sha256"] for k, v in fields.items()}))
    else:
        publish(a.out, dict(engine=a.engine, fields=fields))


if __name__ == "__main__":
    main()
