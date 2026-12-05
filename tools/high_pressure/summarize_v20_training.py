"""Report throughput and PPO updates in a frozen V2.0 training segment."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
import math
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def aggregate(rows):
    batches = [row["sampling"] for row in rows]
    updates = [row["optimization"] for row in rows]
    seconds = {
        field: sum(batch[field] for batch in batches)
        for field in ("rollout_seconds", "update_seconds", "checkpoint_seconds")
    }
    elapsed = sum(seconds.values())
    decisions = sum(batch["decisions"] for batch in batches)
    games = sum(batch["terminal_events"] for batch in batches)
    ratios = [update["after"]["max_abs_log_ratio"] for update in updates]
    kl = [update["after"]["kl"] for update in updates]
    return dict(
        rounds=len(rows), decisions=decisions, games=games, seconds=seconds,
        decisions_per_second=decisions/elapsed,
        rollout_decisions_per_second=decisions/seconds["rollout_seconds"],
        games_per_second=games/elapsed,
        updates_with_abs_log_ratio_at_least_8=sum(ratio >= 8 for ratio in ratios),
        median_kl=median(kl), max_kl=max(kl),
        max_abs_log_ratio=max(ratios),
        max_recompute_error=max(update["before"]["max_abs_log_ratio"] for update in updates),
        median_clip_fraction=median(update["clip_fraction"] for update in updates),
        median_entropy=median(update["entropy"] for update in updates),
        stop_reasons=Counter(update["stop"] for update in updates),
        replacement_seeds=sum(len(batch["turn_limit_replacements"]) for batch in batches),
        training_score=sum(batch["reward_sum"] for batch in batches)/games,
    )


def check_endpoint(root, iteration):
    path = root / "endpoint.json"
    if not path.is_file():
        return None
    endpoint = read(path)
    assert endpoint["iteration"] == iteration
    for name, field in (("training/latest.pt", "checkpoint_sha256"), ("final-policy.pt", "policy_sha256")):
        with (root / name).open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == endpoint[field]
    return endpoint


def summarize(root, report_path):
    origin = read(root / "resume-entry.json")
    first = origin["iteration"] + 1
    paths = sorted((root / "training").glob("iteration-*.json"), key=lambda p: int(p.stem.split("-")[-1]))
    rows = [read(path) for path in paths]
    assert rows and [row["iteration"] for row in rows] == list(range(first, first + len(rows)))
    for row in rows:
        batch = row["sampling"]
        field = batch["fields"]["seven"]
        assert batch["stop_at_focal_placement"] and batch["terminal_events"] == field["games"] == 256
        assert field["warband"]["repeats"] == field["warband"]["live_tail_turns"] == 0
        assert math.isfinite(batch["reward_sum"])
    last = rows[-1]["iteration"]
    result = dict(from_iteration=first-1, through=last,
                  boundary_width=origin["configuration"]["branch"].get("economy_boundary_width", 0),
                  entire=aggregate(rows), first50=aggregate(rows[:50]), last50=aggregate(rows[-50:]))
    endpoint = check_endpoint(root, last)
    if report_path is not None:
        assert endpoint is not None, "A final report requires a sealed endpoint"
        result["endpoint"] = endpoint
        with report_path.open("x", encoding="utf8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "endpoint"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--final-report", type=Path)
    args = parser.parse_args()
    summarize(args.stage.resolve(), args.final_report)
