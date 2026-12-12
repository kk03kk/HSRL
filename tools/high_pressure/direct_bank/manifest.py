"""Bind both splits and all donor seeds for train_v13 protected-seed checks."""
import hashlib
import json
from pathlib import Path
import sys

root, dest = map(Path, sys.argv[1:])
manifest = {"splits": {}}
sources = []
for sp in ("train", "holdout"):
    path = root / sp / "base.jsonl"
    turns = {}
    origins = set()
    with path.open() as stream:
        header = json.loads(next(stream))
        if sp == "train":
            manifest["ranges"] = header["ranges"]
        for line in stream:
            row = json.loads(line)
            t, seed = row["turn"], row["seed"]
            origins.add(seed >> 1)
            turns.setdefault(t, {"provenance": []})["provenance"].append({"seed": seed})
    assert set(turns) == set(range(1, 17))
    sources.append(origins)
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest["splits"][sp] = dict(sha256=sha, origins=len(origins), turns=turns)
manifest["origin_overlap"] = len(sources[0] & sources[1])
assert not manifest["origin_overlap"]
dest.mkdir(parents=True)
for sp in ("train", "holdout"):
    (dest / (sp + ".jsonl")).symlink_to((root / sp / "base.jsonl").resolve())
(dest / "manifest.json").write_text(json.dumps(manifest) + "\n")
