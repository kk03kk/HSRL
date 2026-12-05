"""Replay the original batches and save exact combat frames for every four-tier Hammer winner."""

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import taverngym as tg
import torch
from taverngym._core import WarbandBank


def load(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return json.load(stream)


def target(row):
    last = row["rounds"][-1]
    return row["rank"] == 1 and last["tier"] == 4 and "hammer" in last.get("signatures", ())


class Witness:
    def __init__(self, arena, references):
        self.arena = arena
        self.seats = {i: r["seat"] for i, r in enumerate(references) if target(r)}
        arena.enable_audit_log(list(self.seats))
        self.last_seen = {}
        self.battles = {i: {} for i in self.seats}
        self.final = {}

    def save(self, index, turn, final=False):
        state = json.loads(self.arena.state_json(index))
        seat = self.seats[index]
        combat = next((f for f in state["last_combats"] if f["turn"] == turn and seat in (f["a"], f["b"])), None)
        if combat is not None:
            assert combat["frames"], (index, turn)
            summary = dict(combat=combat, end_health=[(p["health"], p["armor"], p["alive"]) for p in state["players"]])
            self.battles[index][turn] = summary
        if final:
            precombat = json.loads(self.arena.audit_precombat_json(index))
            assert precombat["turn"] == turn and combat is not None
            self.final[index] = precombat

    def observe(self):
        batch = self.arena.observe()
        indices = np.frombuffer(batch[0], "<u4")
        if len(indices):
            turns = np.rint(np.frombuffer(batch[1], "<f4").reshape(len(indices), tg.OBS_FLOATS)[:, 0]*20)
            for raw_index, raw_turn in zip(indices, turns):
                index, turn = int(raw_index), int(raw_turn)
                if index not in self.seats:
                    continue
                last = self.last_seen.get(index, 0)
                if turn > last >= 7:
                    self.save(index, last)
                self.last_seen[index] = turn
        return batch

    def __getattr__(self, name):
        return getattr(self.arena, name)


def run(work, index):
    audits = work.parent
    v6 = audits / "37.2-firestone-v6-20261203"
    high = audits / "37.2-global-curve-high-20261204"
    base = audits / "37.2-global-curve-20261204"
    phase = audits / "37.2-autonomous-20261204/phase-c"
    sys.path.insert(0, str(phase))
    from anchored_checkpoint import load_policy
    from evaluate import runner
    from score import read, sha

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name()
    assert tg.build_is_current(str(work/"source"))
    wheel = read(work/"wheel.json")
    assert sha(work/"package/taverngym/_core.abi3.so") == wheel["native_sha256"]
    high_shard = load(high / f"evaluation/shard-{index}.json.gz")
    old_shard = load(base / f"evaluation/shard-{index}.json.gz")
    specs = read(high/"eval-seeds.json")[250*index:250*(index+1)]
    evaluator = runner(v6)
    bundle = phase/"final-policy.pt"
    assert high_shard["identity"]["policy"] == old_shard["identity"]["policy"] == sha(bundle)
    model, (iteration, _) = load_policy(bundle, evaluator)
    assert iteration == 2734
    native = evaluator.BcArena
    refs = {
        "high": (high_shard["curve"]["rows"], str(high/"pools/holdout.jsonl")),
        "previous": (old_shard["curve"]["rows"], str(base/"pools/holdout.jsonl")),
        "v6": (high_shard["v6"]["rows"], read(v6/"banks/holdout.json")["bank"]),
    }
    out = {}
    for name, (references, path) in refs.items():
        capture = None

        class Arena:
            @staticmethod
            def with_warbands(*args):
                nonlocal capture
                capture = Witness(native.with_warbands(*args), references)
                return capture

        evaluator.BcArena = Arena
        actual = evaluator.play(specs, model, WarbandBank(path), "board-replay-t1")
        records = []
        for i, (row, reference) in enumerate(zip(actual, references, strict=True)):
            for key in ("seed", "seat", "rank", "lobby", "actions", "decisions", "warband"):
                assert row[key] == reference[key], (name, row["seed"], key)
            if i not in capture.seats:
                continue
            turn = reference["rounds"][-1]["turn"]
            capture.save(i, turn, final=True)
            archived_fights = {f["turn"]: f for f in reference["warband"]["focal_combats"]}
            assert set(capture.battles[i]) == {t for t in archived_fights if t >= 7}
            for t, battle in capture.battles[i].items():
                combat = battle["combat"]
                focal_side = int(combat["a"] != reference["seat"])
                assert combat["damage"] == archived_fights[t]["damage"]
                assert ("tie" if combat["winner"] == 2 else "win" if combat["winner"] == focal_side else "loss") == archived_fights[t]["outcome"]
            records.append(dict(row=reference, battles=capture.battles[i], final_before=capture.final[i]))
        out[name] = records
        print(index, name, len(records), flush=True)
    path = work / f"replay-{index}.json.gz"
    temp = path.with_suffix(".partial")
    with gzip.open(temp, "wt", encoding="utf8", compresslevel=2) as stream:
        json.dump(dict(engine=tg.build_info()["source_hash"], arms=out), stream, separators=(",", ":"))
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=lambda p: Path(p).resolve())
    parser.add_argument("shard", type=int)
    args = parser.parse_args()
    run(args.work, args.shard)
