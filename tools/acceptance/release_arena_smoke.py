"""Check strict seven-seat sampling through the installed native entry point."""

import json
from pathlib import Path
import sys

import numpy as np
import taverngym as tg
from taverngym._core import BcArena, WarbandBank


def run(path, seeds):
    bank = WarbandBank(str(path))
    arena = BcArena.with_warbands(seeds, True, 4, bank, 7, 1, 0, "continuous-t1")
    decisions = 0
    while True:
        slots, features, cards, legality = arena.observe()
        count = len(slots) // 4
        if not count:
            break
        assert len(features) == count * tg.OBS_FLOATS * 4 and len(cards) == count * tg.OBS_CARDS * 4
        mask = np.frombuffer(legality, dtype="u1").reshape(count, tg.N_ACTIONS)
        teacher = np.frombuffer(arena.teacher_targets(), dtype="<u2").reshape(count, 3)[:, 0]
        assert mask[np.arange(count), teacher].all()
        arena.step(teacher.tolist())
        decisions += count
    rows = json.loads(arena.results())
    assert len(rows) == len(seeds)
    for row, seed in zip(rows, seeds, strict=True):
        assert row["seed"] == seed and 1 <= row["rank"] <= 8
        detail = row["warband"]
        assert detail["repeats"] == detail["live_tail_turns"] == 0
        first = [entry for entry in detail["installed"] if entry["turn"] == 1]
        assert len(first) == len({entry["donor"] for entry in first}) == 7
        assert {entry["seat"] for entry in first} == set(range(8)) - {row["seat"]}
    return {"natural_games": len(rows), "learner_choices": decisions,
            "donor_frames": sum(row["warband"]["frames"] for row in rows)}


def main(root):
    qualification = json.loads((root / "qualification.json").read_bytes())
    assert tg.build_info()["source_hash"] == qualification["engine"]
    manifests = json.loads((root / "selection/manifest.json").read_bytes())
    holdout = [row["seed"] for row in manifests["warband"][:16]]
    train = list(range(3722587410175000000, 3722587410175000016))
    assert not set(holdout) & set(train)
    output = {"engine": qualification["engine"], "training": run(root / "banks/train.jsonl", train),
              "holdout": run(root / "banks/holdout.jsonl", holdout)}
    with (root / "arena-smoke.json").open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print(json.dumps(output))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
