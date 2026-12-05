"""Derive source-isolated v4 banks without the obsolete replacement-only reserves."""

import hashlib
import json
from pathlib import Path
import re
import sys


ROOT = Path.cwd()
V3 = ROOT.parent / "37.2-firestone-banks-20261202/v3"
DIGEST = {
    "train": "01c997f79f01d3b70f22940af824a3d90dd068f7fee3385c0c795909dd525662",
    "holdout": "21ea957a9ae78875f6420e4bdb7a0c2e7f49aced788dbc12532747445dd67596",
}
MODE = "continuous-handoff-t1"


def write(path, payload):
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    draft.replace(path)


def build(split):
    output = ROOT / "banks"
    output.mkdir(exist_ok=True)
    catalog = json.loads((V3 / f"{split}-tracks.json").read_bytes())
    regular = {key: meta for key, meta in catalog.items() if not meta[1].startswith("reserve-")}
    assert len(catalog) == 7812 and len(regular) == 6048
    assert len({v[0] for v in regular.values()}) == 252
    kept = 0
    seed = re.compile(rb'^\{\s*"seed"\s*:\s*(\d+)\b')
    reserve = re.compile(rb'"source"\s*:\s*"reserve-launch"')
    source_hash, target_hash = hashlib.sha256(), hashlib.sha256()
    target = output / f"{split}.jsonl"
    draft = target.with_suffix(".partial")
    with (V3 / target.name).open("rb") as original, draft.open("wb") as stream:
        header = next(original)
        assert json.loads(header) == {"schema": 1, "patch": "37.2-hsrl", "card_table": 11828733617080658635}
        stream.write(header)
        source_hash.update(header)
        target_hash.update(header)
        for row in original:
            source_hash.update(row)
            match = seed.match(row)
            if (match and match[1].decode() not in regular) or (not match and reserve.search(row)):
                continue
            stream.write(row)
            target_hash.update(row)
            kept += 1
    assert source_hash.hexdigest() == DIGEST[split] and kept == len(regular)
    draft.replace(target)
    write(output / f"{split}-tracks.json", regular)
    write(output / f"{split}-arena.json", {"seven": {"bank": str(target), "mixed": True,
                                                     "seats": 7, "start": 1, "level": 0, "mode": MODE}})
    payload = {"split": split, "source_sha256": source_hash.hexdigest(), "sha256": target_hash.hexdigest(),
               "tracks": kept, "frames": sum(len(v[2]) for v in regular.values()), "bank": str(target)}
    write(output / f"{split}.json", payload)
    print(payload, flush=True)


if __name__ == "__main__":
    build(("train", "holdout")[int(sys.argv[1])])
