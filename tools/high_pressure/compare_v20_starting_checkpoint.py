"""On a sealed promotion panel, report improvement over the campaign's start."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def main(campaign):
    folder = campaign / "confirmation"
    sys.path.insert(0, str(folder))
    from evaluate_v13 import sha
    from score_v13 import describe, load_panel, paired_interval

    launch = read(folder / "launch.json")
    confirmed = read(folder / "results.json")
    assert confirmed["lock"]["candidate_sha256"] == launch["candidate_sha256"]
    parent = read(campaign / "stage-01/parent.json")
    assert parent["iteration"] == 4084
    release = read(folder / "project/deploy/37.2-v2.0.json")
    seed_path = folder / "seeds.json"
    assert sha(seed_path) == launch["seeds_sha256"] == release["evaluation"]["seed_manifest_sha256"]
    seeds = read(seed_path)
    initial, initial_id = load_panel(folder / "starting-4084", seeds, release, baseline=False)
    selected, selected_id = load_panel(folder / "candidate", seeds, release, baseline=False)
    assert (initial_id["iteration"], initial_id["policy"]) == (4084, parent["policy_sha256"])
    assert (selected_id["iteration"], selected_id["policy"]) == (launch["candidate_iteration"], launch["candidate_sha256"])
    settings = release["evaluation"]
    points = settings["placement_reward_tenths"]
    groups = defaultdict(list)
    for s, a, b in zip(seeds, initial, selected, strict=True):
        groups[s["lobby"]].append(points[b-1] - points[a-1])
    bootstrap = settings["paired_bootstrap"]
    summary = dict(starting_policy=initial_id, final_policy=selected_id,
                   starting=describe(initial, points), final=describe(selected, points),
                   delta=sum(map(sum, groups.values()))/(10*len(seeds)),
                   paired_95pct_ci=paired_interval(groups, bootstrap["resamples"], bootstrap["seed"]),
                   purpose="diagnostic only; challenger selected before this panel")
    pending = folder / "starting-checkpoint-comparison.pending"
    pending.write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")
    pending.replace(folder / "starting-checkpoint-comparison.json")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    main(parser.parse_args().campaign.resolve())
