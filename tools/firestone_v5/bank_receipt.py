"""Verify that offline completion preserved all original frames and donor identities."""

from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).digest()


def publish(path, value):
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    draft.replace(path)


def verify(split, output, base):
    reference = json.loads((base / f"{split}.json").read_bytes())
    original = base / f"{split}.jsonl"
    main_hash = sha256()
    prefixes = {}
    with original.open("rb") as stream:
        header = next(stream)
        main_hash.update(header)
        for raw in stream:
            main_hash.update(raw)
            row = json.loads(raw)
            seeds = row["seed"]
            assert seeds not in prefixes
            prefixes[seeds] = row["lobby"], row["source"], len(row["frames"]), canonical(row["frames"])
    assert main_hash.hexdigest() == reference["sha256"]
    bank = output / "bank.jsonl"
    extension = output / "extension.jsonl"
    library_hash = sha256()
    lobby_counts, anchors, survival, recruit_branches, recruit_health, choice_health, replacement_foils, online_source = (
        Counter() for _ in range(8))
    extra_frames, branch_fights = 0, 0
    seen = set()
    with bank.open("rb") as stream, extension.open() as audit:
        new_header = next(stream)
        library_hash.update(new_header)
        assert json.loads(new_header) == (json.loads(header) | {"schema": 2})
        for raw, receipt in zip(stream, audit, strict=True):
            library_hash.update(raw)
            row, record = json.loads(raw), json.loads(receipt)
            seed, frames = row["seed"], row["frames"]
            assert seed not in seen and seed == record["seed"]
            lobby, label, anchor, checksum = prefixes[seed]
            assert row["lobby"] == lobby and row["source"] == label and record["anchor"] == anchor
            assert canonical(frames[:anchor]) == checksum, (split, seed, anchor)
            assert [f["turn"] for f in frames] == list(range(1, 25))
            assert len({f["player"]["hero"] for f in frames}) == 1
            seen.add(seed)
            lobby_counts[lobby] += 1
            anchors[anchor] += 1
            survival.update(record["survival_assumptions"])
            recruit_branches.update(record["recruit_survival_branches"])
            recruit_health.update(turn for turn, _, _ in record["recruit_health_conditioning"])
            choice_health.update(turn for turn, _ in record["mandatory_choice_conditioning"])
            replacement_foils.update(record["replacement_foils"])
            online_source[label] += 1
            assert [fight[0] for fight in record["combats"]] == list(range(anchor, 24))
            extra_frames += 24 - anchor
            branch_fights += len(record["combats"])
    assert seen == prefixes.keys() and len(lobby_counts) == 252 and min(lobby_counts.values()) >= 7
    bank = bank.resolve()
    assert len(prefixes) == reference["tracks"]
    summary = {"split": split, "tracks": len(seen), "frames": len(seen) * 24,
               "prefix_frames": reference["frames"], "extra_frames": extra_frames,
               "equals_v4_prefix": True, "lobbies": len(lobby_counts), "anchors": anchors,
               "offline_combats": branch_fights, "conditional_survivals": survival,
               "recruit_survival_branches": recruit_branches,
               "recruit_health_conditioning": recruit_health,
               "mandatory_choice_conditioning": choice_health,
               "replacement_foils": replacement_foils,
               "source": online_source, "bank": str(bank), "sha256": library_hash.hexdigest(),
               "source_sha256": reference["sha256"], "extension_sha256": digest(extension)}
    assert summary["frames"] == summary["prefix_frames"] + summary["extra_frames"]
    publish(Path(f"banks/{split}.json"), summary)
    publish(Path(f"banks/{split}-arena.json"), {"seven": {"bank": str(bank), "mixed": True,
            "seats": 7, "start": 1, "level": 0, "mode": "locked-replay-t1"}})
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    name, output, baseline = sys.argv[1:]
    verify(name, Path(output), Path(baseline))
