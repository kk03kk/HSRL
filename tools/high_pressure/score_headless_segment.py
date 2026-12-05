"""Score a headless PPO endpoint against the registered headless start."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from compare_percentile_curve import load, summarize
from evaluate_v13 import read, sha
from score_v13 import paired_interval


def main(work):
    release = read(work / "project/deploy/37.2-headless.json")
    endpoint = read(work / "endpoint.json")
    baseline_spec = release["training"]["development_baseline"]
    baseline_path = Path(baseline_spec["path"])
    assert sha(baseline_path) == baseline_spec["sha256"]
    baseline = read(baseline_path)
    before_id, before, _ = load(baseline_path.parent / "evaluation")
    after_id, after, draws = load(work / "evaluation")
    assert before_id == baseline["headless_identity"]
    assert after_id == before_id | dict(iteration=endpoint["iteration"], policy=endpoint["policy_sha256"])
    assert after_id["main_model_only"] and endpoint["iteration"] > release["iteration"]
    assert len(before) == len(after) == release["evaluation"]["games"] and before.keys() == after.keys()
    settings = release["evaluation"]
    rewards = settings["placement_reward_tenths"]
    groups = defaultdict(list)
    for seed, left in before.items():
        right = after[seed]
        assert (left["seat"], left["lobby"]) == (right["seat"], right["lobby"])
        groups[left["lobby"]].append(rewards[right["rank"] - 1] - rewards[left["rank"] - 1])
    assert len(groups) == settings["lobbies"]
    options = settings["paired_bootstrap"]
    result = dict(
        panel="reused-development-monitor", games=len(after), baseline_identity=before_id,
        candidate_identity=after_id, baseline=summarize(before, rewards), candidate=summarize(after, rewards),
        delta=sum(map(sum, groups.values())) / (10 * len(after)), draws=draws,
        paired_ci95=paired_interval(groups, options["resamples"], options["seed"]),
    )
    path = work / "paired-headless.json"
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)
    print(json.dumps(dict(delta=result["delta"], ci=result["paired_ci95"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    main(parser.parse_args().work)
