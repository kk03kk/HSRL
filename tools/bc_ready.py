"""Check the frozen input bundle before the first HSRL BC update."""
import argparse
import csv
import json
import subprocess
from pathlib import Path

from bc_contract import PARAMETERS, TEACHER

SPLITS = Path(__file__).resolve().parents[1] / "deploy" / "slurm" / "bc_splits.tsv"


def check_evaluator_parity(run, previous_pairs, teacher):
    with previous_pairs.open(newline="", encoding="utf-8") as stream:
        expected = {
            int(row["seed"]): (int(row["seat"]), int(row[f"{teacher}_rank"]))
            for row in csv.DictReader(stream)
        }
    count = 0
    for path in (run / "data" / "pilot-original").glob("games-*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            game = json.loads(line)["game"]
            if expected.get(game["seed"]) != (game["seat"], game["rank"]):
                raise ValueError(f"BC arena diverged from strategy evaluator at seed {game['seed']}")
            count += 1
    if count != 128:
        raise ValueError("Incomplete evaluator parity probe")
    return count


def examine(run):
    data = run / "data"
    splits = {}
    seeds = set()
    for line in SPLITS.read_text(encoding="utf-8").splitlines():
        name, start, count, field, capture = line.split()
        first, games = int(start), int(count)
        manifest = json.loads((data / name / "manifest.json").read_text(encoding="utf-8"))
        audit = json.loads((data / name / "audit.json").read_text(encoding="utf-8"))
        if (
            (manifest["first_seed"], manifest["games"], manifest["field"]) != (first, games, field)
            or audit["games"] != games
            or bool(manifest["rows"]) != (capture == "rows")
        ):
            raise ValueError(f"{name}: frozen split differs from its plan")
        span = set(range(first, first + games))
        if not span.isdisjoint(seeds):
            raise ValueError(f"{name}: seeds overlap a different split")
        seeds.update(span)
        splits[name] = {"manifest": manifest, "audit": audit}
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--parity", type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    splits = examine(run)
    cpu = json.loads((run / "preflight-cpu.json").read_text(encoding="utf-8"))
    gpu = json.loads((run / "preflight-cuda-full.json").read_text(encoding="utf-8"))
    fingerprint = gpu["engine"]["source_hash"]
    rules = gpu.get("rules", "37.0.3")
    teacher = TEACHER[rules]
    for probe in (cpu, gpu):
        if (
            probe["engine"]["source_hash"] != fingerprint or not probe["backward_ok"]
            or probe.get("rules", "37.0.3") != rules
            or probe.get("teacher", TEACHER["37.0.3"]) != teacher
            or probe["optimizer_updates"] != 0 or probe["parameters"] != PARAMETERS[rules]
            or probe["unchanged_games_when_labelling"] != 8
        ):
            raise ValueError("Incomplete model or labelling preflight")
    if (
        gpu["input_rows"] != 768 or not gpu["checkpoint_roundtrip"]
        or gpu["paired_forward_only_games"] != 8 or gpu["peak_cuda_allocated_bytes"] <= 0
    ):
        raise ValueError("The production-size CUDA preflight is incomplete")
    if any(
        (x["manifest"]["source_hash"], x["manifest"]["rules"], x["manifest"]["teacher"])
        != (fingerprint, rules, teacher) for x in splits.values()
    ):
        raise ValueError("The prepared shards use a different engine, rules or teacher")
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=SPLITS.parents[2], text=True
    ).strip()
    result = {
        "source_commit": commit,
        "ready_for_bc": True, "optimizer_updates": 0,
        "rules": rules, "teacher": teacher,
        "strategy_evaluator_parity_games": check_evaluator_parity(run, args.parity, teacher),
        "engine_fingerprint": fingerprint, "parameters": gpu["parameters"], "gpu": gpu["gpu"],
        "cuda_batch": gpu["input_rows"], "peak_cuda_allocated_bytes": gpu["peak_cuda_allocated_bytes"],
        "checkpoint_roundtrip": gpu["checkpoint_roundtrip"],
        "paired_forward_only_games": gpu["paired_forward_only_games"],
        "train": ["train-original", "train-mixed"], "development": ["dev-original", "dev-mixed"],
        "independent_holdout": ["test-original", "test-mixed"],
        "placement_utility": gpu["placement_utility"],
        "splits": {name: x["audit"] for name, x in splits.items()},
    }
    output = run / "preparation.json"
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temp.replace(output)
    (run / "READY_FOR_BC").write_text(fingerprint + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "splits"}), flush=True)


if __name__ == "__main__":
    main()
