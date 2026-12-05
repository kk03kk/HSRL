"""Score a continuation against the frozen V2.0 paired baseline."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from evaluate_v13 import read, sha
from score_v13 import describe, load_shard, paired_interval


def score(work, baseline_only=False):
    project = work / "project"
    release = read(project / "deploy/37.2-v2.0.json")
    arena, settings = release["arena"], release["evaluation"]
    baseline = settings["continuation_baseline"]
    seeds = project / arena["runtime"] / settings["seed_manifest"]
    assert sha(seeds) == settings["seed_manifest_sha256"]
    panel = read(seeds)
    assert len(panel) == len({row["seed"] for row in panel}) == settings["games"]
    assert len({row["lobby"] for row in panel}) == settings["lobbies"]
    baseline_summary = project / baseline["results"]
    assert sha(baseline_summary) == baseline["results_sha256"]
    expected = read(baseline_summary)
    assert expected["policy"] == release["policy"]["sha256"]
    assert expected["seed_manifest"] == baseline["original_seed_manifest_sha256"]
    endpoint = None if baseline_only else read(work / "endpoint.json")
    if endpoint is not None:
        assert endpoint["from_iteration"] >= release["iteration"] and endpoint["iteration"] > endpoint["from_iteration"]
        assert sha(work / "training/latest.pt") == endpoint["checkpoint_sha256"]
        assert sha(work / "final-policy.pt") == endpoint["policy_sha256"]
        assert endpoint["config"]["branch"]["policy_package_sha256"] == release["policy"]["sha256"]
    prior, current = [], []
    keys = ("seed", "seat", "lobby")
    size = settings["shard_size"]
    for i, start in enumerate(range(0, len(panel), size)):
        path = project / baseline["directory"] / f"unified-{i}.json.gz"
        assert sha(path) == baseline["shard_sha256"][path.name]
        record = load_shard(path)
        assert record["engine"] == arena["engine"] and record["bank"] == arena["holdout_bank_sha256"]
        before = record["rows"]
        after = before
        if endpoint is not None:
            record = load_shard(work / "evaluation" / f"shard-{i}.json.gz")
            assert record["identity"] == dict(
                engine=arena["engine"], wheel_sha256=arena["wheel_sha256"], iteration=endpoint["iteration"],
                seed_manifest=settings["seed_manifest_sha256"], policy=endpoint["policy_sha256"],
                bank=arena["holdout_bank_sha256"], ghost_policy=arena["ghost_policy"],
            )
            after = record["rows"]
        for spec, left, right in zip(panel[start:start + size], before, after, strict=True):
            for row in (left, right):
                assert all(row[k] == spec[k] for k in keys)
                assert type(row["rank"]) is int and row["rank"] in range(1, 9)
            prior.append(left["rank"])
            current.append(right["rank"])
    reward = settings["placement_reward_tenths"]
    reference = describe(prior, reward)
    assert reference["hsrl_score"] == expected["unified"]["score"]
    assert reference["ranks"] == [row[1] for row in expected["unified"]["rank_counts"]]
    result = {"baseline": reference, "baseline_policy": release["policy"]["sha256"]}
    if endpoint is not None:
        grouped = defaultdict(list)
        for spec, old, new in zip(panel, prior, current, strict=True):
            grouped[spec["lobby"]].append(reward[new - 1] - reward[old - 1])
        bootstrap = settings["paired_bootstrap"]
        interval = paired_interval(grouped, bootstrap["resamples"], bootstrap["seed"])
        result.update(candidate=describe(current, reward), iteration=endpoint["iteration"],
                      candidate_policy=endpoint["policy_sha256"],
                      delta=sum(map(sum, grouped.values())) / (10 * len(panel)),
                      paired_95pct_ci=interval, promotion_pass=interval[0] > 0)
        target = work / "results.json"
        draft = target.with_suffix(".pending")
        draft.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
        draft.replace(target)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    score(args.work.resolve(), args.baseline_only)
