import numpy as np, os, sys, json, hashlib, gc
import taverngym as tg
from taverngym._core import BcArena, WarbandBank
from pathlib import Path

w = Path(os.environ["W"])
sys.path.insert(0, str(w))
from lobby_course import OPTIONS


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


x = Path(os.environ["X"])
assert tg.build_is_current(x / "tier")


def run(bank, base, count):
    seeds = list(range(base, base + count))
    masks = list(OPTIONS[10][:count])
    ar = BcArena.with_warbands(seeds, True, 8, bank, 7, 1, 0, "board-replay-t1", lobby_masks=masks)
    rng = np.random.default_rng(123)
    steps = 0
    while True:
        slots, feats, cards, legal = ar.observe()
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


for level in ["base", "plus", "stretch"]:
    for i, sp in enumerate(["train", "holdout"]):
        path = x / "v2" / sp / (level + ".jsonl")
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
