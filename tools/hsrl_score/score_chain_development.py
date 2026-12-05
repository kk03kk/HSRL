"""Score a taught core on matched natural games after held-out chain validation."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import taverngym as tg


def read(path):
    return json.loads(path.read_bytes())


def main(args):
    folder = args.research
    student = folder / "student"
    fit = read(student / "fit.json")
    output = student / "natural-score.json"
    if fit["decision"] != "needs-natural-game-validation":
        result = dict(decision=fit["decision"], counts=fit["counts"])
    else:
        sys.path.insert(0, str(args.scorer))
        from score_v13 import describe, paired_interval

        rules = tg.hsrl_config_json()
        reward = (10, 5, 0, -1, -2, -4, -7, -10)
        groups = defaultdict(list)
        before, after = [], []
        errors = dict(baseline=Counter(), candidate=Counter())
        steps = {}
        for index in (3, 4):
            reference = read(folder / f"guided-trace-{index}.json")
            candidate = read(student / "natural" / f"guided-trace-{index}.json")
            assert reference["split"] == candidate["split"] == "dev"
            assert reference["iteration"] == candidate["iteration"] == fit["iteration"]
            for a, b in zip(reference["games"], candidate["games"], strict=True):
                seed = a["seed"]
                assert (seed, a["seat"]) == (b["seed"], b["seat"])
                lobby = json.loads(tg.Game(seed, rules).state_json())["lobby_races"]
                before.append(a["rank"])
                after.append(b["rank"])
                groups[lobby].append(reward[b["rank"] - 1] - reward[a["rank"] - 1])
            for side, root, trace in (("baseline", folder, reference),
                                      ("candidate", student / "natural", candidate)):
                audit = read(root / f"findings-{index}.jsonl.json")
                assert audit["counts"].get("replay_illegal", 0) == 0
                errors[side].update(audit["categories"])
                steps[side] = steps.get(side, 0) + trace["counts"]["decisions"]
        assert len(before) == len(after) == 384
        inc, taught = describe(before, reward), describe(after, reward)
        delta = taught["hsrl_score"] - inc["hsrl_score"]
        a, b = (errors[side]["reorder_terminal_gain"] for side in ("baseline", "candidate"))
        interval = paired_interval(groups, 12000, 37204084)
        decision = "requires-review"
        if a >= 10 and b <= a / 2 and delta >= -0.03 and interval[1] >= 0:
            decision = "development-gate-passed"
        result = dict(decision=decision, baseline=inc, candidate=taught, delta=delta, paired_95pct_ci=interval,
                      cases_per_arm=errors, decisions_per_arm=steps, fit=fit)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research", type=Path)
    parser.add_argument("scorer", type=Path)
    main(parser.parse_args())
