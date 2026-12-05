"""Verify frozen source boards and play the T12 overlay to natural placements."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import taverngym as tg
from taverngym._core import BcArena, WarbandBank

from build_t12_pool import digest, power, read


def originals(v6, donors, split, wanted):
    raw_bank = Path(read(v6 / "banks" / f"{split}.json")["source_bank"])
    with raw_bank.open("rb") as stream:
        next(stream)
        for line in stream:
            row = json.loads(line)
            if row["seed"] in wanted:
                yield row["seed"], row
    if split == "train":
        for path in sorted(donors.glob("donors-*.jsonl.gz")):
            with gzip.open(path, "rt", encoding="utf8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["seed"] in wanted:
                        yield row["seed"], row


def check_origins(v6, donors, pools, split, receipt):
    pool = pools / receipt["path"]
    assert digest(pool) == receipt["sha256"]
    with pool.open("rb") as stream:
        header = json.loads(next(stream))
        assert header["schema"] == 4 and header["turn"] == 12
        payload = {row["seed"]: row for row in map(json.loads, stream)}
    meta = {row["seed"]: row for row in receipt["provenance"]}
    assert payload.keys() == meta.keys() and len(payload) == receipt["count"]
    seen = set()
    for seed, source in originals(v6, donors, split, payload):
        assert seed not in seen
        actual = source["frames"][11]
        assert actual["turn"] == 12 and source["lobby"] == meta[seed]["lobby"]
        assert source["source"] == meta[seed]["source"]
        current = payload[seed]
        raw = actual["player"]
        assert current["tier"] == raw["tier"]
        for a, b in zip(current["board"], raw["board"], strict=True):
            ignored = {"pool_copies", "pool_parts", "mods"}
            assert {k: v for k,v in a.items() if k not in ignored} == {
                k: v for k,v in b.items() if k not in ignored}
        assert 4500 <= power(raw["board"]) == meta[seed]["power"] <= 5500
        seen.add(seed)
    assert seen == payload.keys()
    return payload, meta


def play(specs, bank, workers, *, focal=False):
    arena = BcArena.with_warbands([s["seed"] for s in specs], True, workers, bank, 7, 1, 0,
                                  "board-replay-t1", stop_at_focal_placement=focal)
    for _ in range(10_100):
        indices, _, _, mask = arena.observe()
        n = len(indices) // 4
        if not n:
            break
        legal = np.frombuffer(mask, "u1").reshape(n, tg.N_ACTIONS)
        chosen = legal.argmax(1)
        if (multi := legal.sum(1) > 1).any():
            chosen[multi] = np.frombuffer(arena.teacher_targets(), "<u2").reshape(n, 3)[multi, 0]
        assert (chosen < tg.N_ACTIONS).all() and legal[np.arange(n), chosen].all()
        arena.step(chosen.tolist())
    rows = json.loads(arena.results())
    for spec, row in zip(specs, rows, strict=True):
        assert all(row[k] == spec[k] for k in ("seed", "lobby", "seat"))
        assert 1 <= row["rank"] <= 8
    return rows


def verify_rows(rows, meta, base_receipt):
    counts = Counter()
    touched = set()
    for row in rows:
        trace = row["warband"]
        slots = [frame for frame in trace["installed"] if frame["turn"] == 12]
        ghosts = [trace["t12_ghost"]] if "t12_ghost" in trace else []
        drawn = slots + ghosts
        assert len({x["donor"] for x in drawn}) == len(drawn)
        for frame in drawn:
            checked = meta[frame["donor"]]
            assert frame["power"] == checked["power"] and 4500 <= frame["power"] <= 5500
            counts["cross_lobby"] += checked["lobby"] != row["lobby"]
        if drawn:
            touched.add(row["lobby"])
        if ghosts:
            counts["ghost_draws"] += 1
        for frame in trace["installed"]:
            if frame["turn"] != 12:
                assert base_receipt["anchors"][str(frame["donor"])][0] == row["lobby"]
        for combat in trace["focal_combats"]:
            if combat["turn"] != 12:
                continue
            if combat["opponent"] is None:
                assert len(ghosts) == 1
                counts["focal_ghost_fights"] += 1
            else:
                assert len([f for f in slots if f["seat"] == combat["opponent"]]) == 1
            counts["focal_fights"] += 1
            counts[combat["outcome"]] += 1
            counts["positive_damage"] += combat["damage"] > 0
        counts["live_draws"] += len(slots)
    counts["lobbies_with_t12_draws"] = len(touched)
    assert counts["cross_lobby"] > 0 and counts["focal_ghost_fights"] > 0 and counts["positive_damage"] > 0
    return dict(counts)


def main(a):
    manifest = read(a.pools / "manifest.json")["splits"]
    specs = read(a.specs)[0]
    assert len(specs) == len({s["lobby"] for s in specs}) == 252
    result = {}
    compositions = {}
    seed_sets = {}
    for split, receipt in manifest.items():
        payload, meta = check_origins(a.v6, a.donors, a.pools, split, receipt)
        seed_sets[split] = set(meta)
        compositions[split] = {tuple(sorted((m["card"] & 0xffff, m["golden"]) for m in r["board"]))
                               for r in payload.values()}
        assert len(compositions[split]) == len(meta)
        base = read(a.v6 / "banks" / f"{split}.json")
        overlay = WarbandBank(base["bank"], t12_pool=str(a.pools / receipt["path"]))
        rows = play(specs, overlay, 8)
        checks = verify_rows(rows, meta, base)
        # Compare baseline through T11 and test pool determinism plus focal termination.
        control = play(specs[:48], WarbandBank(base["bank"]), 4)
        for new, old in zip(rows[:48], control, strict=True):
            assert [r for r in new["rounds"] if r["turn"] < 12] == [r for r in old["rounds"] if r["turn"] < 12]
            assert [r for r in new["warband"]["focal_combats"] if r["turn"] < 12] == [
                r for r in old["warband"]["focal_combats"] if r["turn"] < 12]
        repeated = play(specs[:48], overlay, 1)
        assert repeated == rows[:48]
        focal = play(specs[:48], overlay, 4, focal=True)
        assert [r["rank"] for r in focal] == [r["rank"] for r in repeated]
        result[split] = dict(boards=len(meta), origin_exact=True, completed=len(rows),
                             prefix_match=48, deterministic_replays=48, focal_rank_match=48, **checks)
        print(split, result[split], flush=True)
    assert not seed_sets["train"] & seed_sets["holdout"]
    assert not compositions["train"] & compositions["holdout"]
    report = dict(engine=tg.build_info()["source_hash"], source_sets_disjoint=True,
                  compositions_disjoint=True, splits=result)
    (a.pools / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v6", "donors", "specs", "pools"):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    main(parser.parse_args())
