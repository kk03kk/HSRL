"""Drive the v4 native arena without a model and check the handoff bookkeeping."""

import json
from pathlib import Path

import numpy as np
from taverngym._core import BcArena, WarbandBank


def read(path):
    return json.loads(Path(path).read_bytes())


def run(threads, bank, seeds):
    arena = BcArena.with_warbands(seeds, True, threads, bank, 7, 1, 0, "continuous-handoff-t1")
    for _ in range(8000):
        indices, _, _, _ = arena.observe()
        if not indices:
            return json.loads(arena.results())
        teacher = np.frombuffer(arena.teacher_targets(), "<u2").reshape(-1,3)
        arena.step(teacher[:,0].tolist())
    raise AssertionError("CPU smoke exceeded budget")


def main():
    bank = WarbandBank("banks/train.jsonl")
    seeds = [3722587411501481574, 3722587411501298236]
    seeds += [row["seed"] for row in read("bank-seeds.json")[:30]]
    a = run(1, bank, seeds)
    b = run(8, bank, seeds)
    assert a == b
    fights = 0
    for row, seed in zip(a, seeds, strict=True):
        assert row["seed"] == seed
        stats = row["warband"]
        assert not stats["splices"] and not stats["repeats"]
        all_seats = {x["seat"] for x in stats["installed"]}
        for seat in all_seats:
            old = [x["turn"] for x in stats["installed"] if x["seat"]==seat]
            more = [x for x in stats.get("continued_boards", []) if x["seat"]==seat]
            if more:
                assert more[0]["turn"] == max(old) + 1
                assert len({x["hero"] for x in more}) == 1
                fights += len(more)
    assert fights > 0
    receipt = {"games":len(a),"live_combat_boards":fights,"parallel_replay_identical":True,"engine":__import__("taverngym").build_info()}
    Path("bank-smoke.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt,flush=True)


if __name__ == "__main__":
    main()
