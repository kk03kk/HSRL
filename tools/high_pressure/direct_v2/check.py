import gc
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import taverngym as tg
from taverngym._core import BcArena, WarbandBank

w = Path(os.environ["N"])
sys.path.insert(0, str(w))
from lobby_course import OPTIONS


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


x = Path(os.environ["V"])
assert tg.build_is_current(x / "build/candidate")


def run(bank, base, count):
    seeds = list(range(base, base + count))
    masks = list(OPTIONS[10][:count])
    ar = BcArena.with_warbands(seeds, True, 8, bank, 7, 1, 0, "board-replay-t1", lobby_masks=masks)
    rng = np.random.default_rng(123)
    steps = 0
    while True:
        slots, feats, _cards, legal = ar.observe()
        assert np.frombuffer(feats, "<f4").size == np.frombuffer(legal, "u1").size // 335 * 4707, (
            len(slots),
            len(feats),
            len(legal),
        )
        if not slots:
            break
        x = np.frombuffer(legal, "u1").reshape(-1, 335)
        assert np.isfinite(np.frombuffer(feats, "<f4")).all()
        choice = (rng.random(x.shape) * x).argmax(1)
        assert x[np.arange(len(choice)), choice].all()
        ar.step(choice.tolist())
        steps += len(choice)
    rows = json.loads(ar.results())
    assert len(rows) == count
    for r, mask in zip(rows, masks):
        assert r["lobby"] == mask and 1 <= r["rank"] <= 8
        heroes = {}
        levels = {}
        unique = set()
        donors = {}
        for f in r["warband"]["installed"]:
            assert heroes.setdefault(f["seat"], f["hero"]) == f["hero"]
            p = f["seat"]
            assert f["tier"] >= levels.get(p, 0), f
            levels[p] = f["tier"]
            k = (f["turn"], f["donor"] // 2)
            assert k not in unique
            unique.add(k)
            if f["turn"] > 16:
                assert f["donor"] == donors[p]
            donors[p] = f["donor"]
    print("games/actions", count, steps, flush=True)
    return rows


for i, sp in enumerate(["train", "holdout"]):
    for level in ["base", "crest", "bridge"] if sp == "train" else ["neutral"]:
        path = x / (sp + "B") / "pool" / (level + ".jsonl")
        wheel = json.loads((x / "build/candidate/runtime/wheel.json").read_bytes())
        assert tg.build_info()["source_hash"] == wheel["engine"]
        assert sha(tg.build_info()["file"]) == wheel["native_sha256"]
        assert any(tg.Game(372214, tg.hsrl_config_json()).legal_mask(0))
        bank = WarbandBank(str(path))
        base = 116000 + i * 1000
        rows = run(bank, base, 252)
        assert rows == run(bank, base, 252)
        checks = {
            (f["source_turn"], f["donor"]): [] for r in rows for f in r["warband"]["installed"]
        }
        for r in rows:
            for f in r["warband"]["installed"]:
                checks[f["source_turn"], f["donor"]].append(r["lobby"])
        with path.open() as stream:
            next(stream)
            for line in stream:
                row = json.loads(line)
                for lobby in checks.pop((row["turn"], row["seed"]), []):
                    assert all(
                        not (v["races"] & 1023) or (v["races"] & lobby) for v in row["board"]
                    )
        assert not checks
        del bank
        gc.collect()
        print("PASS", sp, flush=True)
    print("CPU_OK", flush=True)
