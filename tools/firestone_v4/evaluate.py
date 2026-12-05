"""Evaluate frozen policies in paired natural games under the v3 and v4 environments."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np
import taverngym as tg
from taverngym._core import BcArena, WarbandBank
from taverngym.ppo_train import inputs, make_model, model_output
import torch


ROOT = Path.cwd()
AUDITS = ROOT.parent
NIGHT = AUDITS / "37.2-firestone-night-20261203"
V3 = AUDITS / "37.2-firestone-banks-20261202/v3"
SEEDS = {"bank": (3722587510000000000, 8), "dev": (3722587520000000000, 16),
         "independent": (3722587530000000000, 33)}
CHUNK = 252


def read(path):
    return json.loads(path.read_bytes())


def manifest():
    prior = {item["seed"] for item in read(NIGHT / "seeds.json")}
    sources = {int(seed) for split in ("train", "holdout")
               for seed in read(ROOT / f"banks/{split}-tracks.json")}
    config = tg.hsrl_config_json()
    for panel, (first, quota) in SEEDS.items():
        counts = Counter()
        rows = []
        for seed in range(first, first + 100000):
            lobby = read_game_lobby(tg.Game(seed, config))
            if counts[lobby] == quota:
                continue
            counts[lobby] += 1
            rows.append({"seed": seed, "seat": seed % 8, "lobby": lobby})
            if len(rows) == 252 * quota:
                break
        assert set(counts.values()) == {quota} and len(counts) == 252
        assert not (prior | sources) & {x["seed"] for x in rows}
        (ROOT / f"{panel}-seeds.json").write_text(json.dumps(rows, separators=(",", ":")) + "\n")
        print(panel, len(rows), flush=True)


def read_game_lobby(game):
    return json.loads(game.state_json())["lobby_races"]


def array(data, shape, dtype):
    return np.frombuffer(data, dtype=dtype).reshape(shape)


@torch.inference_mode()
def play(specs, model, bank, mode):
    seeds = [s["seed"] for s in specs]
    arena = BcArena.with_warbands(seeds, True, 8, bank, 7, 1, 0, mode)
    while True:
        slots, features, cards, legal = arena.observe()
        n = len(slots) // 4
        if not n:
            break
        mask = array(legal, (n, tg.N_ACTIONS), "u1")
        if not np.all(mask.sum(axis=1) >= 1):
            raise ValueError("Arena exposed a position without legal moves")
        select = mask.sum(axis=1) > 1
        actions = mask.argmax(axis=1)
        if select.any():
            tensors = inputs(array(features, (n, tg.OBS_FLOATS), "<f4")[select],
                             array(cards, (n, tg.OBS_CARDS), "<i4")[select], mask[select])
            scores = model_output(model, *tensors, "bf16").logits
            actions[select] = scores.argmax(dim=1).cpu().numpy()
            if not np.all(mask[select, actions[select]]):
                raise ValueError("Policy selected a masked action")
        arena.step(actions.tolist())
    rows = json.loads(arena.results())
    for row, spec, formation in zip(rows, specs, arena.formations(), strict=True):
        assert all(row[k] == value for k, value in spec.items())
        assert not row["warband"]["repeats"]
        if mode == "continuous-handoff-t1":
            assert not row["warband"]["splices"]
        row["formations"] = formation
    return rows


@lru_cache(maxsize=1)
def load_bank(path):
    return WarbandBank(str(path))


@lru_cache(maxsize=1)
def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    identity = checkpoint["iteration"], checkpoint["meta"]["source"]
    return make_model(checkpoint["model"], 256), identity


def evaluate(panel, environment, arm, index):
    manifest_file = ROOT / f"{panel}-seeds.json"
    seeds = read(manifest_file)
    specs = seeds[index * CHUNK:(index + 1) * CHUNK]
    assert len(specs) == CHUNK
    old = environment == "v3"
    bank_split = "holdout" if panel != "dev" else "train"
    bank_path = (V3 if old else ROOT / "banks") / f"{bank_split}.jsonl"
    mode = "continuous-t1" if old else "continuous-handoff-t1"
    checkpoint = Path(read(NIGHT / "endpoint.json")["checkpoint"]) if arm == "1880" else ROOT / arm / "latest.pt"
    model, (iteration, engine) = load_model(checkpoint)
    if arm == "1880":
        assert iteration == 1880 and engine == "607cc8252519601f"
    else:
        assert engine == tg.build_info()["source_hash"]
    rows = play(specs, model, load_bank(bank_path), mode)
    directory = ROOT / "evaluation" / panel / f"{environment}-{arm}"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{index:02d}.json.gz"
    temporary = target.with_suffix(".partial")
    with gzip.open(temporary, "wt", compresslevel=2) as stream:
        json.dump({"engine": tg.build_info()["source_hash"], "iteration": iteration, "arm": arm,
                   "panel": panel, "split": bank_split, "environment": environment, "rows": rows},
                  stream, separators=(",", ":"))
    temporary.replace(target)
    print(panel, environment, arm, index, "completed", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("manifest", *SEEDS))
    p.add_argument("environment", nargs="?", choices=("v3", "v4"))
    p.add_argument("arm", nargs="?")
    p.add_argument("index", nargs="?", type=int)
    p.add_argument("--count", type=int, default=1)
    args = p.parse_args()
    if args.panel == "manifest":
        manifest()
    else:
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest")
        for index in range(args.index, args.index + args.count):
            evaluate(args.panel, args.environment, args.arm, index)
