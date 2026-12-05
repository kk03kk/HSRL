"""Build independent global pools with Firestone percentile targets."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from build_global_curve import scaled
from build_t12_pool import digest, power, read
from rescale_global_curve import original_tracks


RANGES = (
    (3, 6), (3, 7), (9, 20), (16, 33), (27, 52), (50, 97), (81, 170),
    (145, 390), (340, 1050), (760, 2400), (1700, 5300), (4100, 10300),
    (8100, 23500), (14000, 30000), (17500, 36000), (21000, 42000),
    (24500, 48000), (28000, 54000), (31500, 60000), (35000, 66000),
)
PERCENTILES = (
    *((20, 80),) * 6, (27, 82), (35, 84), (43, 86), (50, 87),
    (55, 88), (60, 89), (65, 90), (70, 89),
)


def quantile(values, fraction):
    index = (len(values) - 1) * fraction
    left = int(index)
    right = min(left + 1, len(values) - 1)
    return values[left] + (index - left) * (values[right] - values[left])


def target(human, turn, fraction):
    source = min(turn, len(PERCENTILES))
    lower, upper = RANGES[source - 1]
    low_pct, high_pct = PERCENTILES[source - 1]
    value = quantile(human[source], (low_pct + (high_pct - low_pct) * fraction) / 100)
    value = min(upper, max(lower, value))
    if turn != source:
        new_lower, new_upper = RANGES[turn - 1]
        value = new_lower + (value - lower) * (new_upper - new_lower) / (upper - lower)
    return round(value)


def build(args):
    manifest_path = args.baseline / "manifest.json"
    previous = read(manifest_path)
    stats = read(args.human)
    assert stats["hashes"] == {split: pool["sha256"] for split, pool in previous["splits"].items()}
    human = {row["turn"]: sorted(value[0] for value in row["rows"]) for row in stats["results"]}
    assert sum(map(len, human.values())) == 4912 and len(human[13]) == 276
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(ranges=RANGES, late_source_rounds=previous["late_source_rounds"],
                  finale_rank_lock=True, human_sha256=digest(args.human),
                  calibrating_percentiles=PERCENTILES, baseline_manifest_sha256=digest(manifest_path),
                  splits={})
    for split, pool in previous["splits"].items():
        source = args.baseline / pool["path"]
        assert digest(source) == pool["sha256"]
        grouped = defaultdict(list)
        with source.open(encoding="utf-8") as stream:
            header = json.loads(next(stream))
            for line in stream:
                board = json.loads(line)
                grouped[board["turn"]].append(board)
        needed = {row["seed"] for rows in grouped.values() for row in rows}
        originals = {}
        for seed, lobby, teacher, frames in original_tracks(args, split):
            if seed in needed:
                originals[seed] = lobby, teacher, dict(frames)
                needed.remove(seed)
        assert not needed, sorted(needed)

        dest = args.output / source.name
        turns = {}
        with dest.open("w", encoding="utf-8") as stream:
            write = lambda value: print(json.dumps(value, separators=(",", ":")), file=stream)
            write(header | dict(ranges=RANGES, finale_rank_lock=True))
            for turn, (lower, upper) in enumerate(RANGES, 1):
                prior = pool["turns"][str(turn)]
                entries = []
                floor_adjustments = 0
                rows = grouped[turn]
                for index, (row, entry) in enumerate(zip(rows, prior["provenance"], strict=True)):
                    seed = row["seed"]
                    lobby, teacher, frames = originals[seed]
                    original = frames[turn]
                    raw = power(original["board"])
                    assert (seed, lobby, teacher, raw) == (entry["seed"], entry["lobby"], entry["source"], entry["raw_power"])
                    assert row == dict(turn=turn, seed=seed, **scaled(original, entry["power"]))
                    value = target(human, turn, (index + .5) / len(rows))
                    positive_stats = sum(unit[field] > 0 for unit in original["board"] for field in ("atk", "hp"))
                    floor_adjustments += value < positive_stats
                    value = max(value, positive_stats)
                    assert lower <= value <= upper
                    write(dict(turn=turn, seed=seed, **scaled(original, value)))
                    entries.append(entry | dict(power=value, baseline_power=entry["power"], ratio=round(value / raw, 6)))
                values = [e["power"] for e in entries]
                turns[str(turn)] = prior | dict(
                    provenance=entries, min_power=min(values), median_power=median(values), max_power=max(values),
                    scaled=sum(e["power"] != e["raw_power"] for e in entries), floor_adjustments=floor_adjustments,
                )
                print(split, turn, len(values), min(values), median(values), max(values), floor_adjustments, flush=True)
        result["splits"][split] = dict(sha256=digest(dest), path=dest.name, turns=turns)
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "v6", "long", "donors", "human", "output"):
        parser.add_argument(arg, type=Path)
    build(parser.parse_args())
