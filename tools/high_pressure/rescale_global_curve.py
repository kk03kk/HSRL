"""Change global-curve stats while retaining the exact template pool and sampling order."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from build_global_curve import RANGES, frozen_tracks, recorded_tracks, scaled
from build_t12_pool import digest, power, read


HIGH_RANGES = (*RANGES[:7], (200, 400), (500, 1200), (1200, 2500), (2500, 5000),
               (5000, 8000), (8000, 12000), (12000, 15000), (15000, 18000),
               (18500, 21500), (21900, 24800), (25300, 28100), (28700, 31400),
               (32100, 34700))


def original_tracks(a, split):
    yield from frozen_tracks(read(a.v6 / "banks" / f"{split}.json"))
    ref = "holdout-reference" if split == "holdout" else "training-reference"
    source = a.long / f"{ref}.jsonl.gz"
    assert digest(source) == read(a.long / "long-reference.json")[ref]["sha256"]
    yield from recorded_tracks(source, from_turn=14)
    if split == "train":
        for path in sorted(a.donors.glob("donors-*.jsonl.gz")):
            yield from recorded_tracks(path, from_turn=7)


def rebuild(a):
    previous = read(a.baseline / "manifest.json")
    assert tuple(map(tuple, previous["ranges"])) == RANGES
    ranges = tuple(map(tuple, read(a.ranges))) if a.ranges else HIGH_RANGES
    if len(ranges) != 20 or ranges[:7] != RANGES[:7] or any(
        not (isinstance(lo, int) and isinstance(hi, int) and 1 <= lo <= hi) for lo, hi in ranges
    ):
        raise ValueError("Expected twenty valid ranges with T1–T7 matching the original curve")
    a.output.mkdir(exist_ok=True, parents=True)
    output = dict(ranges=ranges, late_source_rounds=previous["late_source_rounds"],
                  baseline_manifest_sha256=digest(a.baseline / "manifest.json"), splits={})
    for split, base in previous["splits"].items():
        source = a.baseline / base["path"]
        assert digest(source) == base["sha256"]
        rows_by_turn = defaultdict(list)
        with source.open(encoding="utf8") as stream:
            header = json.loads(next(stream))
            for line in stream:
                row = json.loads(line)
                rows_by_turn[row["turn"]].append(row)
        needed = {row["seed"] for rows in rows_by_turn.values() for row in rows}
        originals = {}
        for seed, lobby, source_name, frames in original_tracks(a, split):
            if seed in needed:
                originals[seed] = lobby, source_name, dict(frames)
                needed.remove(seed)
        assert not needed, sorted(needed)
        header["ranges"] = ranges
        dest = a.output / source.name
        rounds = {}
        with dest.open("w", encoding="utf8") as stream:
            print(json.dumps(header, separators=(",", ":")), file=stream)
            for turn, (lo, hi) in enumerate(ranges, 1):
                info = base["turns"][str(turn)]
                rows = rows_by_turn[turn]
                assert len(rows) == info["n"]
                provenance = []
                for index, (row, entry) in enumerate(zip(rows, info["provenance"], strict=True)):
                    seed = row["seed"]
                    lobby, source_name, originals_by_turn = originals[seed]
                    original = originals_by_turn[turn]
                    original_power = power(original["board"])
                    assert (seed, lobby, source_name, original_power) == (
                        entry["seed"], entry["lobby"], entry["source"], entry["raw_power"])
                    assert row == dict(turn=turn, seed=seed, **scaled(original, entry["power"]))
                    target = entry["power"] if turn <= 7 else lo + (hi-lo)*(2*index+1)//(2*len(rows))
                    revised = dict(turn=turn, seed=seed, **scaled(original, target))
                    print(json.dumps(revised, separators=(",", ":")), file=stream)
                    provenance.append(entry | dict(power=target, baseline_power=entry["power"],
                                                   ratio=round(target/original_power, 6)))
                values = [r["power"] for r in provenance]
                assert lo <= min(values) <= max(values) <= hi
                rounds[turn] = info | dict(provenance=provenance, min_power=min(values), max_power=max(values),
                                           scaled=sum(r["power"] != r["raw_power"] for r in provenance))
        output["splits"][split] = dict(sha256=digest(dest), path=dest.name, turns=rounds)
        print(split, [(t, r["n"], r["min_power"], r["max_power"]) for t, r in rounds.items()], flush=True)
    (a.output / "manifest.json").write_text(json.dumps(output, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "v6", "long", "donors", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--ranges", type=Path)
    rebuild(parser.parse_args())
