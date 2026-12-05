"""Score a taught core on matched natural games from its develop split."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import taverngym as tg


def read(path):
    return json.loads(path.read_bytes())


def main(research, frozen_scorer, shards, games, measure_unclassified=False):
    student = research / "student"
    fit = read(student / "fit.json")
    result = dict(decision=fit["decision"], counts=fit["counts"])
    meets_chain_gate = fit["decision"] == "needs-natural-game-validation"
    diagnostic = measure_unclassified and fit["decision"] == "known-correct-chain-regression"
    if meets_chain_gate or diagnostic:
        sys.path.insert(0, str(frozen_scorer))
        from score_v13 import describe, paired_interval

        rules = tg.hsrl_config_json()
        reward = (10, 5, 0, -1, -2, -4, -7, -10)
        groups = defaultdict(list)
        before, after = [], []
        seen = set()
        errors = defaultdict(lambda: defaultdict(int))
        for index in shards:
            reference = read(research / f"guided-trace-{index}.json")
            candidate = read(student / "natural" / f"guided-trace-{index}.json")
            assert reference["split"] == candidate["split"] == "dev"
            assert reference["iteration"] == candidate["iteration"] == fit["iteration"]
            for a, b in zip(reference["games"], candidate["games"], strict=True):
                seed = a["seed"]
                assert (seed, a["seat"]) == (b["seed"], b["seat"])
                assert seed not in seen
                seen.add(seed)
                lobby = json.loads(tg.Game(seed, rules).state_json())["lobby_races"]
                before.append(a["rank"])
                after.append(b["rank"])
                groups[lobby].append(reward[b["rank"] - 1] - reward[a["rank"] - 1])
            for side, root in (("baseline", research), ("candidate", student / "natural")):
                audit = read(root / f"findings-{index}.jsonl.json")
                assert audit["counts"].get("replay_illegal", 0) == 0
                for label, count in audit["categories"].items():
                    errors[side][label] += count
        assert len(before) == len(after) == games
        inc, taught = describe(before, reward), describe(after, reward)
        delta = taught["hsrl_score"] - inc["hsrl_score"]
        a, b = (errors[side]["reorder_terminal_gain"] for side in ("baseline", "candidate"))
        interval = paired_interval(groups, 12000, 37204084)
        decision = "requires-review"
        if a >= 10 and b <= a / 2 and delta >= -0.03 and interval[1] >= 0:
            decision = "development-gate-passed" if meets_chain_gate else "requires-review-on-controls"
        result = dict(decision=decision, baseline=inc, candidate=taught, delta=delta,
                      paired_95pct_ci=interval, cases_per_arm=errors, fit=fit)
    (student / "natural-score.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research", type=Path)
    parser.add_argument("scorer", type=Path)
    parser.add_argument("--shards", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--games", type=int, default=384)
    parser.add_argument("--measure-unclassified", action="store_true")
    args = parser.parse_args()
    main(args.research, args.scorer, args.shards, args.games, args.measure_unclassified)
