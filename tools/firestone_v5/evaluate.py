"""Run fixed-model environment qualification, bounded reward checks and throughput."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import taverngym as tg
from taverngym._core import BcArena, WarbandBank

from bank_receipt import publish
from v4_evaluate import array, load_model, play, read, CHUNK


ROOT = Path.cwd()
V4 = ROOT.parent / "37.2-firestone-v4-prep-20261203"
MODES = {"v4": "continuous-handoff-t1", "v5": "locked-replay-t1"}


def bank(environment, split="holdout"):
    path = read(ROOT / f"banks/{split}.json")["bank"] if environment == "v5" else V4 / f"banks/{split}.jsonl"
    return WarbandBank(str(path))


def model(arm, production=False):
    night = ROOT.parent / "37.2-firestone-night-20261203"
    if arm == "1880":
        path = Path(read(night / "endpoint.json")["checkpoint"])
    else:
        path = (ROOT / "production" if production else ROOT) / arm / "latest.pt"
    policy, (iteration, engine) = load_model(path)
    if arm == "1880":
        assert iteration == 1880 and engine == read(ROOT / "plan.json")["base_source"]
    else:
        if production:
            assert iteration > 1880
        else:
            assert iteration == 1880 + read(ROOT / "plan.json")["probe_rounds"]
        assert engine == tg.build_info()["source_hash"]
    return policy, iteration


def check_locked(rows):
    for row in rows:
        warband = row["warband"]
        assert not any(warband.get(key) for key in ("splices", "repeats", "live_tail_turns", "continued_boards"))
        tracks = defaultdict(list)
        for frame in warband["installed"]:
            tracks[frame["seat"]].append((frame["turn"], frame["donor"]))
        assert len(tracks) == len({x[0][1] for x in tracks.values()}) == 7
        assert all(len(set(seed for _, seed in frames)) == 1 for frames in tracks.values())
        assert all([t for t, _ in frames] == list(range(1, len(frames) + 1)) for frames in tracks.values())


def check_cpu():
    warbands = bank("v5", "train")
    lookup = read(ROOT / "bank-seeds.json")
    seeds = [3722587411501481574, 3722587411501298236, *(s["seed"] for s in lookup[:30])]
    def run(threads):
        arena = BcArena.with_warbands(seeds, True, threads, warbands, 7, 1, 0, MODES["v5"])
        for _ in range(8000):
            indices, _, _, mask = arena.observe()
            if not indices:
                return json.loads(arena.results())
            labels = np.frombuffer(arena.teacher_targets(), "<u2").reshape(-1, 3)[:, 0]
            legal = array(mask, (len(labels), tg.N_ACTIONS), "u1")
            assert legal[np.arange(len(labels)), labels].all()
            arena.step(labels.tolist())
        raise RuntimeError("native teacher smoke exceeded driver guard")
    one, eight = run(1), run(8)
    check_locked(one)
    assert one == eight
    receipt = {"games": len(one), "parallel_replay_identical": True, "engine": tg.build_info()}
    publish(ROOT / "bank-smoke.json", receipt)
    print(receipt, flush=True)


def evaluate(panel, arm, index, environment):
    specs = read(ROOT / f"{panel}-seeds.json")[index * CHUNK:(index + 1) * CHUNK]
    assert len(specs) == CHUNK
    warbands = bank(environment)
    policy, iteration = model(arm, production=panel == "independent")
    start = perf_counter()
    rows = play(specs, policy, warbands, MODES[environment])
    duration = perf_counter() - start
    if environment == "v5":
        check_locked(rows)
    directory = ROOT / "evaluation" / panel / f"{environment}-{arm}"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{index:02d}.json.gz"
    temporary = target.with_suffix(".partial")
    with gzip.open(temporary, "wt", compresslevel=2) as stream:
        json.dump({"engine": tg.build_info()["source_hash"], "iteration": iteration,
                   "seconds": duration, "rows": rows}, stream, separators=(",", ":"))
    temporary.replace(target)
    print(panel, arm, index, len(rows), round(duration, 2), flush=True)


def benchmark():
    import gc
    import resource

    model1880, _ = model("1880")
    specs = read(ROOT / "bank-seeds.json")
    performance = defaultdict(list)
    for repeat in range(2):
        for environment in (("v4", "v5") if repeat == 0 else ("v5", "v4")):
            started = perf_counter()
            library = bank(environment)
            load_seconds = perf_counter() - started
            play(specs[:32], model1880, library, MODES[environment])
            started = perf_counter()
            rows = play(specs[32:288], model1880, library, MODES[environment])
            seconds = perf_counter() - started
            decisions = sum(row["decisions"] for row in rows)
            performance[environment].append({"games": len(rows), "seconds": seconds, "load_seconds": load_seconds,
                "games_per_second": len(rows) / seconds, "decisions_per_second": decisions / seconds})
            del library
            gc.collect()
    output = {"engine": tg.build_info()["source_hash"], "gpu": torch.cuda.get_device_name(),
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "rates": performance}
    publish(ROOT / "bank-performance.json", output)
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("cpu", "benchmark", "bank", "reward", "independent"))
    parser.add_argument("arm", nargs="?", choices=("1880", "A", "B", "control-A"))
    parser.add_argument("index", nargs="?", type=int)
    parser.add_argument("--environment", choices=tuple(MODES), default="v5")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    if args.panel == "cpu":
        check_cpu()
    elif args.panel == "benchmark":
        benchmark()
    else:
        evaluate(args.panel, args.arm, args.index, args.environment)
        if args.panel=="bank" and args.index==0 and not (ROOT / "bank-performance.json").exists():
            benchmark()
        if args.panel=="bank" and args.index==0 and not (ROOT / "preflight-restore.json").exists():
            import subprocess
            import sys

            arm=read(ROOT / "plan.json")["approved_plan_reward"]
            subprocess.run([sys.executable, str(ROOT / "train.py"), arm, "verify", "--restore-receipt-only"], check=True)
