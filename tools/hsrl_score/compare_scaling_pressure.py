"""Pair rare scaling opportunities across two banks on the exact same games."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path


def load_panel(folder):
    cases = defaultdict(dict)
    seeds = set()
    policies = set()
    for index in range(4):
        path = folder / f"cases-{index}.jsonl.gz"
        manifest = json.loads(path.with_suffix(".json").read_bytes())
        start, length = manifest["start"], manifest["counts"]["games"]
        span = range(start, start + length)
        assert seeds.isdisjoint(span)
        seeds.update(span)
        policies.add(manifest["policy_sha256"])
        with gzip.open(path, "rt", encoding="utf8") as stream:
            for row in map(json.loads, stream):
                seed = row["seed"]
                tag = row["category"]
                assert seed in span and seed not in cases[tag]
                cases[tag][seed] = (row["turn"], row["original"] in row["actions"])
    assert len(seeds) == 8192 and len(policies) == 1
    return seeds, policies.pop(), cases


def compare(before, after):
    earlier = {seed: row for seed, row in before.items() if row[0] <= 7}
    later = {seed: row for seed, row in after.items() if row[0] <= 7}
    assert earlier == later
    return dict(before=len(before), after=len(after), before_purchases=sum(row[1] for row in before.values()),
                after_purchases=sum(row[1] for row in after.values()), shared=len(before.keys() & after.keys()),
                only_before=len(before.keys() - after.keys()), only_after=len(after.keys() - before.keys()),
                before_turns=Counter(row[0] for row in before.values()),
                after_turns=Counter(row[0] for row in after.values()))


def main(args):
    before, after = map(load_panel, (args.before, args.after))
    assert before[:2] == after[:2]
    seeds, model, baseline = before
    candidate = after[2]
    result = dict(games=len(seeds), model=model, categories={
        tag: compare(baseline.get(tag, {}), candidate.get(tag, {}))
        for tag in sorted(baseline.keys() | candidate.keys())
    })
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "output"):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
