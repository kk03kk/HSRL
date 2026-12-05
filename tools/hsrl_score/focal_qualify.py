"""Qualify the PPO-only terminal boundary against the locked v6 wheel."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import taverngym as tg
from taverngym._core import BcArena, WarbandBank

from parity import trace as legacy_trace
from score import publish, read, sha


def trace(bank, seeds, *, early):
    args = (seeds, True, 8, bank, 7, 1, 0, "board-replay-t1")
    arena = BcArena.with_warbands(*args, stop_at_focal_placement=True) if early else BcArena.with_warbands(*args)
    digest = sha256()
    started = perf_counter()
    for _ in range(20_000):
        obs = arena.observe()
        if not obs[0]:
            seconds = perf_counter() - started
            rows = json.loads(arena.results())
            ends = []
            for index, (seed, row) in enumerate(zip(seeds, rows, strict=True)):
                game = json.loads(arena.state_json(index))
                assert seed == row["seed"] and row["rank"] == game["players"][row["seat"]]["placement"]
                assert not game["turn_limit_end"] and game["truncated_combats"] == 0
                if not early or row["rank"] == 1:
                    assert game["phase"] == "GameOver"
                elif game["phase"] != "GameOver":
                    assert not game["players"][row["seat"]]["alive"]
                ends.append(dict(turn=game["turn"], phase=game["phase"]))
            return dict(rows=rows, ends=ends, trace_sha256=digest.hexdigest(), seconds=seconds)
        labels = arena.teacher_targets()
        chosen = np.frombuffer(labels, "<u2").reshape(-1, 3)[:, 0]
        mask = np.frombuffer(obs[3], "u1").reshape(len(chosen), tg.N_ACTIONS)
        assert mask[np.arange(len(chosen)), chosen].all()
        for block in (*obs, labels):
            digest.update(len(block).to_bytes(8, "little"))
            digest.update(block)
        arena.step(chosen.tolist())
    raise RuntimeError("v6 focal qualification exceeded its step guard")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("v6", type=Path)
    parser.add_argument("--reference", action="store_true")
    a = parser.parse_args()
    work, v6 = a.work, a.v6
    protocol = read(work / "37.2-hsrl-score.json")
    expected = protocol["arena"]
    v6_runtime = expected["engine"]
    engine = tg.build_info()["source_hash"]
    bank_path = v6 / "banks/train.jsonl"
    bank_hash = sha(bank_path)
    assert bank_hash == expected["train_bank_sha256"]
    bank = WarbandBank(str(bank_path))
    start = protocol["decision_review"]["validation_seed_end"] + 50_000
    seeds = list(range(start, start + 256))
    full = trace(bank, seeds, early=False)
    if a.reference:
        assert engine == v6_runtime
        publish(work / "v6-reference.json", dict(engine=engine, **full))
        return

    previous = read(work / "v6-reference.json")
    assert previous["engine"] == v6_runtime and engine != v6_runtime
    assert all(previous[k] == full[k] for k in ("trace_sha256", "rows", "ends"))
    early = trace(bank, seeds, early=True)
    assert early["trace_sha256"] == full["trace_sha256"]
    for left, right in zip(full["rows"], early["rows"], strict=True):
        assert left.keys() == right.keys()
        for key in left.keys() - {"warband"}:
            assert left[key] == right[key], (left["seed"], key)
        lwar, rwar = left["warband"], right["warband"]
        assert lwar["focal_combats"] == rwar["focal_combats"], left["seed"]
        assert lwar["installed"][:len(rwar["installed"])] == rwar["installed"], left["seed"]
    turns_saved = [a["turn"] - b["turn"] for a, b in zip(full["ends"], early["ends"], strict=True)]
    ranks = Counter(row["rank"] for row in early["rows"])
    assert min(turns_saved) >= 0 and sum(turns_saved) > 0 and ranks[1] and ranks[8]

    parity = read(work / "legacy-parity-v6.json")
    assert parity["engine"] == v6_runtime and parity["identical_trajectory"]
    for name, mixed in (("original", False), ("mixed", True)):
        observed = legacy_trace(mixed)
        assert observed["trace_sha256"] == parity["trace_sha256"][name]
    publish(work / "legacy-parity.json", dict(parity, engine=engine))
    wheel = read(work / "wheel.json")
    assert sha(Path(wheel["wheel"])) == wheel["sha256"]
    publish(work / "focal-parity.json", dict(
        engine=engine, v6_engine=v6_runtime, wheel_sha256=wheel["sha256"], v6_train_bank_sha256=bank_hash,
        full_lobby_identical=True, focal_trajectory_identical=True, games=len(seeds), rank_counts=ranks,
        total_turns_saved=sum(turns_saved), games_with_turns_saved=sum(n > 0 for n in turns_saved),
        lanes_ended_at_focal_placement=sum(x["phase"] != "GameOver" for x in early["ends"]),
        full_seconds=full["seconds"], focal_seconds=early["seconds"], trace_sha256=early["trace_sha256"],
        source_commit=(work / "source-commit.txt").read_text().strip(),
    ))


if __name__ == "__main__":
    main()
