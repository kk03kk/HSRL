"""Keep independent, unboosted long source games for the late-pressure audit."""

from collections import Counter, defaultdict
import gzip
from hashlib import file_digest
import heapq
import json
from pathlib import Path


ROOT = Path.cwd()
AUDIT = ROOT.parent / "37.2-firestone-banks-20261202"
V3 = AUDIT / "v3"
PER_LOBBY = 4


def main():
    occupied = set()
    for split in ("train", "holdout"):
        occupied.update(map(int, json.loads((V3 / f"{split}-tracks.json").read_bytes())))
    cohorts = defaultdict(list)
    seen = set()
    shards = sorted((AUDIT / "donors").glob("*.jsonl.gz"))
    assert len(shards) == 16
    for shard in shards:
        with gzip.open(shard, "rb") as stream:
            for raw in stream:
                track = json.loads(raw)
                seed = track["seed"]
                assert seed not in seen
                seen.add(seed)
                frames = track["frames"]
                if seed in occupied or len(frames) < 15:
                    continue
                assert track["source"].startswith("firestone-teacher-")
                assert len(frames) == frames[-1]["turn"]
                split = "training-reference" if seed % 2 == 0 else "holdout-reference"
                choices = cohorts[split, track["lobby"]]
                score = (len(frames), seed, track, raw)
                if len(choices) < PER_LOBBY:
                    heapq.heappush(choices, score)
                elif score[:2] > choices[0][:2]:
                    heapq.heapreplace(choices, score)
    metadata = {}
    for split in ("training-reference", "holdout-reference"):
        items = [entry for (group, _), tracks in sorted(cohorts.items()) if group == split for entry in sorted(tracks)]
        turns = Counter()
        power = defaultdict(list)
        path = ROOT / f"{split}.jsonl.gz"
        with gzip.open(path, "wb", compresslevel=4) as stream:
            for _, _, track, raw in items:
                stream.write(raw)
                for frame in track["frames"][12:]:
                    turn = frame["turn"]
                    turns[turn] += 1
                    power[turn].append(sum(m["hp"]+m["atk"] for m in frame["player"]["board"]))
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        metadata[split] = {
            "original_games": len(items), "lobbies": len({e[2]["lobby"] for e in items}),
            "frames_after_t12": turns, "power_observations": power, "sha256": digest,
        }
    (ROOT / "long-reference.json").write_text(json.dumps(metadata, separators=(",", ":")) + "\n")
    print({k:{a:v for a,v in value.items() if a!="power_observations"} for k,value in metadata.items()})


if __name__ == "__main__":
    main()
