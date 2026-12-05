"""Bind the verified, split-disjoint bank to this immutable training directory."""
import json
from pathlib import Path
import sys


def bind(root, previous):
    root, previous = root.resolve(), previous.resolve()
    sets = []
    for split in ("train", "holdout"):
        tracks = json.loads((root/f"banks/{split}-tracks.json").read_bytes())
        proof = json.loads((root/f"banks/{split}-proof.json").read_bytes())
        assert len(tracks) == proof["tracks"] and min(proof["minimum_natural_donors_t1_t14"]) >= 7
        assert proof["reserved_through_turn"] == 100
        coverage = {}
        for lobby, kind, powers in tracks.values():
            if kind == "reserve-launch":
                assert len(powers) >= 100
                coverage[lobby] = coverage.get(lobby, 0) + 1
        assert len(coverage) == 252 and set(coverage.values()) == {7}
        sets.append(set(tracks))
    assert not sets[0] & sets[1]
    arena = json.loads((previous/"banks/arena.json").read_bytes())
    assert set(arena) == {"seven"} and arena["seven"]["mode"] == "continuous-t1"
    arena["seven"]["bank"] = str(root/"banks/train.jsonl")
    (root/"banks/arena.json").write_text(json.dumps(arena,indent=2)+"\n")


if __name__ == "__main__":
    bind(*map(Path, sys.argv[1:]))
