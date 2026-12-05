"""Check board-only replay and evaluate the frozen V1.1 model."""

import argparse
from collections import defaultdict
import gzip
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import taverngym as tg
from taverngym._core import BcArena, WarbandBank
from taverngym.warband import Fields

from v4_evaluate import CHUNK, load_model, play as play_cuda, read
from taverngym.ppo_train import FixedBatchPolicy


ROOT = Path.cwd()
V4 = ROOT.parent / "37.2-firestone-v4-prep-20261203"
NIGHT = ROOT.parent / "37.2-firestone-night-20261203"
MODE = "board-replay-t1"


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def write_receipt(path, payload):
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")
    draft.replace(path)


def library(split):
    r = read(ROOT / f"banks/{split}.json")
    assert sha(r["bank"]) == r["sha256"]
    return WarbandBank(r["bank"]), r


def check_rows(rows, assets):
    anchors = assets["anchors"]
    for row in rows:
        trace = row["warband"]
        assert not any(trace.get(k) for k in ("splices", "repeats", "live_tail_turns", "continued_boards"))
        assert trace["frames"] == len(trace["installed"])
        assert trace["frozen_replays"] == sum(f["turn"] > 20 for f in trace["installed"])
        seats = defaultdict(list)
        for f in trace["installed"]:
            assert 1 <= f["tier"] <= 7 and f["hero"] >= 0 and f["seat"] != row["seat"]
            assert anchors[str(f["donor"])][0] == row["lobby"]
            seats[f["seat"]].append(f)
        assert len(seats) == len({fs[0]["donor"] for fs in seats.values()}) == 7
        for fs in seats.values():
            assert [f["turn"] for f in fs] == list(range(1, len(fs) + 1))
            assert len({f["donor"] for f in fs}) == len({f["hero"] for f in fs}) == 1
            if len(fs) > 20:
                assert len({(f["power"], f["tier"]) for f in fs[19:]}) == 1


def long_game_fixture(seed, asset):
    """Exercise native replay past T20 without turning a fixture into a rated game."""
    with TemporaryDirectory(dir=ROOT) as scratch:
        path = Path(scratch) / "plateau.jsonl"
        frames = [{"board": [], "tier": 1}] * 19 + [{"board": [], "tier": 4}]
        with path.open("w", encoding="utf8") as f:
            f.write(json.dumps({k: asset[k] for k in ("schema", "patch", "card_table")}) + "\n")
            for number, bits in enumerate(combinations(range(10), 5)):
                lobby = sum(1 << i for i in bits)
                for slot in range(7):
                    f.write(json.dumps(dict(seed=number * 7 + slot, lobby=lobby, frames=frames)) + "\n")
        bank = WarbandBank(str(path))
        arena = BcArena.with_warbands([seed], True, 1, bank, 7, 1, 0, MODE)
        tiers = {}
        for _ in range(200):
            before = json.loads(arena.state_json(0))
            turn = before["turn"]
            if turn in (20, 21, 22):
                tiers[turn] = {p["tier"] for p in before["players"] if p["id"] != seed % 8 and p["alive"]}
            if turn == 22:
                assert tiers == {20: {1}, 21: {4}, 22: {4}}
                return
            slots, _, _, mask = arena.observe()
            assert slots and turn < 22
            arena.step([int(np.frombuffer(mask, "u1").argmax())])
        raise RuntimeError("long fixture failed to reach T22")


def cpu():
    train = Fields(ROOT / "banks/train-arena.json")
    holdout = Fields(ROOT / "banks/holdout-arena.json")
    a, b = (read(ROOT / f"banks/{split}.json") for split in ("train", "holdout"))
    assert train.identity["seven"]["bank_sha256"] == a["sha256"]
    assert holdout.identity["seven"]["bank_sha256"] == b["sha256"]
    assert not (a["anchors"].keys() & b["anchors"].keys())
    specs = read(ROOT / "bank-seeds.json")
    assert not {str(s["seed"]) for s in specs} & (a["anchors"].keys() | b["anchors"].keys())
    seeds = [x["seed"] for x in specs[:64]]
    cards = read(ROOT / "source/crates/taverngym/data/cards-37.2.json")["cards"]

    def run(threads):
        arena = train(seeds, "seven", threads)
        initial = {}
        for _ in range(9000):
            indices, _, _, mask = arena.observe()
            if not indices:
                rows = json.loads(arena.results())
                check_rows(rows, a)
                assert len(initial) == len(seeds)
                for idx, row in enumerate(rows):
                    t1 = {f["seat"]: f["hero"] for f in row["warband"]["installed"] if f["turn"] == 1}
                    assert initial[idx] == t1
                return rows
            ids = np.frombuffer(indices, "<u4")
            legal = np.frombuffer(mask, "u1").reshape(len(ids), tg.N_ACTIONS)
            labels = np.frombuffer(arena.teacher_targets(), "<u2").reshape(-1, 3)[:, 0]
            assert legal[np.arange(len(ids)), labels].all()
            for idx in set(map(int, ids)) - initial.keys():
                s = json.loads(arena.state_json(idx))
                if s["turn"] == 1:
                    players = {p["id"]: p for p in s["players"] if p["id"] != seeds[idx] % 8}
                    for p in players.values():
                        hero = cards[p["hero"]]
                        assert p["armor"] == hero["armor"], (hero["id"], p["health"], p["armor"], hero["armor"])
                        patchwerk = any(cards[q["card"]]["id"] == "TB_BaconShop_HP_035" for q in p["powers"])
                        assert p["health"] == (60 if patchwerk else 30), (hero["id"], p["health"])
                    initial[idx] = {i: p["hero"] for i, p in players.items()}
            arena.step(labels.tolist())
        raise RuntimeError("board-only CPU smoke exceeded driver guard")

    single, parallel = run(1), run(8)
    assert single == parallel
    long_game_fixture(seeds[0], a)
    write_receipt(ROOT / "cpu-smoke.json", dict(engine=tg.build_info(), games=len(single),
                  hero_armor_seats=len(single) * 7, hero_health_seats=len(single) * 7,
                  parallel_replay_identical=True,
                  split_seeds_disjoint=True, terminal_template_verified_through_turn=22))


def model_and_specs(device):
    r = read(NIGHT / "endpoint.json")
    assert r["iteration"] == 1880 and sha(r["checkpoint"]) == r["sha256"]
    if device == "cuda":
        policy, (iteration, engine) = load_model(r["checkpoint"])
    else:
        state = torch.load(r["checkpoint"], map_location="cpu", weights_only=False)
        iteration, engine = state["iteration"], state["meta"]["source"]
        policy = FixedBatchPolicy(256).eval()
        policy.load_state_dict(state["model"], strict=True)
    assert iteration == 1880 and engine == "607cc8252519601f"
    return policy, read(ROOT / "bank-seeds.json")


@torch.inference_mode()
def play(specs, model, bank, mode, device):
    if device == "cuda":
        return play_cuda(specs, model, bank, mode)
    arena = BcArena.with_warbands([s["seed"] for s in specs], True, 8, bank, 7, 1, 0, mode)
    while True:
        slots, features, cards, legal = arena.observe()
        n = len(slots) // 4
        if not n:
            break
        mask = np.frombuffer(legal, "u1").reshape(n, tg.N_ACTIONS)
        count = mask.sum(axis=1)
        assert (count > 0).all()
        select = count > 1
        actions = mask.argmax(axis=1)
        if select.any():
            x = torch.from_numpy(np.frombuffer(features, "<f4").reshape(n, tg.OBS_FLOATS)[select])
            c = torch.from_numpy(np.frombuffer(cards, "<i4").reshape(n, tg.OBS_CARDS)[select])
            m = torch.from_numpy(mask[select])
            with torch.autocast("cpu", dtype=torch.bfloat16):
                actions[select] = model(x, c, m).logits.argmax(dim=1).numpy()
            assert mask[select, actions[select]].all()
        arena.step(actions.tolist())
    rows = json.loads(arena.results())
    for row, spec, formation in zip(rows, specs, arena.formations(), strict=True):
        assert all(row[k] == expected for k, expected in spec.items())
        row["formations"] = formation
    return rows


def panel(index, device):
    policy, specs = model_and_specs(device)
    cohort = specs[index * CHUNK:(index + 1) * CHUNK]
    assert len(cohort) == CHUNK
    bank, receipt = library("holdout")
    start = perf_counter()
    rows = play(cohort, policy, bank, MODE, device)
    check_rows(rows, receipt)
    directory = ROOT / ("evaluation" if device == "cuda" else "evaluation-cpu")
    directory.mkdir(exist_ok=True)
    path = directory / f"{index:02d}.json.gz"
    temporary = path.with_suffix(".partial")
    with gzip.open(temporary, "wt", compresslevel=2) as f:
        json.dump(dict(engine=tg.build_info()["source_hash"], iteration=1880,
                       device=device, seconds=perf_counter() - start, rows=rows), f, separators=(",", ":"))
    temporary.replace(path)
    print("panel", index, len(rows), flush=True)


def benchmark(device):
    policy, specs = model_and_specs(device)
    paths = {"v4": (str(V4 / "banks/holdout.jsonl"), "continuous-handoff-t1"),
             "v6": (read(ROOT / "banks/holdout.json")["bank"], MODE)}
    results = defaultdict(list)
    for k in ("v4", "v6", "v6", "v4"):
        path, mode = paths[k]
        started = perf_counter()
        bank = WarbandBank(path)
        load_seconds = perf_counter() - started
        play(specs[:32], policy, bank, mode, device)
        start = perf_counter()
        rows = play(specs[32:288], policy, bank, mode, device)
        elapsed = perf_counter() - start
        results[k].append(dict(load_seconds=load_seconds, seconds=elapsed, games=len(rows),
                               decisions_per_second=sum(r["decisions"] for r in rows) / elapsed,
                               games_per_second=len(rows) / elapsed))
        del bank
        print(k, results[k][-1], flush=True)
    path = "performance.json" if device == "cuda" else "performance-cpu.json"
    write_receipt(ROOT / path, dict(engine=tg.build_info()["source_hash"], device=device,
                  gpu=torch.cuda.get_device_name() if device == "cuda" else None, rates=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("cpu", "panel", "benchmark"))
    parser.add_argument("index", type=int, nargs="?")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert tg.build_is_current(str(ROOT / "source"))
    assert (tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS) == (4131, 130, 335)
    if args.kind == "panel":
        panel(args.index, args.device)
    elif args.kind == "benchmark":
        benchmark(args.device)
    else:
        cpu()
