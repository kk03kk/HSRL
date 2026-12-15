"""Run both policies on the same starts. Discard both results on a combat cutoff."""

import gzip
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace


_CUTOFF = re.compile(
    r"seed ([0-9]+) seat ([0-7]) turn [1-9][0-9]*: invalid terminal game; "
    r"turn_limit=false combat_truncations=[1-9][0-9]* recruit_truncations=0 "
    r"placements=\[1, 2, 3, 4, 5, 6, 7, 8\]"
)


def replacement(error, seeds, first, shard, attempt, mask):
    match = _CUTOFF.fullmatch(str(error))
    if match is None:
        raise error
    old, seat = map(int, match.groups())
    index = seeds.index(old)
    if old % 8 != seat or index // 50 != shard:
        raise ValueError("Cutoff outside the active seat or shard") from error
    start = (first // 10**9 + 30) * 10**9 + (attempt * 3000 + index) * 100000
    for new in range(start + seat, start + 100000, 8):
        if mask(new, 10) == mask(old, 10) and new not in seeds:
            return index, new
    raise ValueError("No same-lobby substitute in the assigned block") from error


def save(path, data):
    path.write_text(json.dumps(data))


def main(root, finish):
    sys.path.insert(0, os.environ["N"])
    from evaluate_v3 import digest, evaluate, finish_panel, read
    from lobby_course import mask
    from paired_lobby import compare, load_panel

    project = Path(os.environ["X"]) / "tier"
    models = {k: read(root / f"{k}.json") for k in "ab"}
    ev = models["a"]["evaluation"]
    manifest = project / models["a"]["artifacts"] / ev["seeds"]
    original = read(manifest)
    assert digest(manifest) == ev["seeds_sha256"] and len(set(original)) == len(original) == 3000
    for model in models.values():
        assert model["evaluation"] == ev and model["arena"] == models["a"]["arena"]
        assert digest(project / model["policy"]["path"]) == model["policy"]["sha256"]

    def contract(k, path, folder):
        release = read(root / f"{k}.json")
        h = digest(path)
        release["evaluation"].update(seeds=str(path), seed_manifest=str(path),
                                     seeds_sha256=h, seed_manifest_sha256=h)
        target = folder / f"{k}.json"
        save(target, release)
        return target

    if not finish:
        for i in range(int(os.environ["SLURM_PROCID"]), 60, int(os.environ["LANES"])):
            seeds, log = original.copy(), []
            for attempt in range(8):
                folder = root / f"raw-{i}-{attempt}"
                folder.mkdir()
                path = folder / "seeds.json"
                save(path, seeds)
                paths = {}
                try:
                    for k in "ba":
                        release = contract(k, path, folder)
                        evaluate(SimpleNamespace(project=project, release=release, index=i,
                                                 output=folder / k, policy=None, capture_boards=True))
                        paths[k] = str(folder / k / f"candidate-{i}.json.gz")
                except RuntimeError as error:
                    j, new = replacement(error, seeds, original[0], i, attempt, mask)
                    print(i, k, seeds[j], new, flush=True)
                    log.append([k, seeds[j], new])
                    seeds[j] = new
                    continue
                save(root / f"{i}.ok", dict(paths=paths, log=log, seeds=seeds[i*50:(i+1)*50]))
                break
            else:
                raise RuntimeError(f"Paired retry limit reached on shard {i}")
        return

    items = [read(root / f"{i}.ok") for i in range(60)]
    seeds = [s for item in items for s in item["seeds"]]
    assert len(set(seeds)) == len(seeds) == 3000
    assert all(a % 8 == b % 8 and mask(a, 10) == mask(b, 10) for a, b in zip(original, seeds))
    manifest = root / "paired.json"
    save(manifest, seeds)
    save(root / "replacements.json", [event for item in items for event in item["log"]])
    panels = []
    for k, model in models.items():
        out = root / k
        out.mkdir()
        release = contract(k, manifest, out)
        policy = model["policy"]["sha256"]
        for i, item in enumerate(items):
            with gzip.open(item["paths"][k]) as stream:
                data = json.load(stream)
            assert data["policy_sha256"] == policy and data["engine"] == model["arena"]["engine"]
            assert data["bank"] == model["arena"]["holdout_bank_sha256"]
            assert [row["seed"] for row in data["rows"]] == item["seeds"]
            assert all(row["lobby"] == mask(row["seed"], 10) and row["seat"] == row["seed"] % 8
                       for row in data["rows"])
            data.update(original_manifest=data["seed_manifest"], seed_manifest=digest(manifest))
            with gzip.open(out / f"candidate-{i}.json.gz", "wt", compresslevel=2) as stream:
                json.dump(data, stream)
        finish_panel(out, release, manifest, project / "crates/taverngym/data/cards-37.2.json",
                     policy, model["iteration"], project)
        panels.append(load_panel(out)[2])
    save(root / "comparison.json", compare(*panels))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "finish"):
        raise SystemExit("Usage: paired_run.py SCORES [finish]")
    main(Path(sys.argv[1]), len(sys.argv) == 3)
