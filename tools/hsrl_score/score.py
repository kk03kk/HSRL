"""Frozen scoring contract and exact rank-ledger verification."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import random


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".partial")
    draft.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    draft.replace(path)


def tenths(protocol, rank):
    if type(rank) is not int or not 1 <= rank <= 8:
        raise ValueError(f"Invalid natural placement {rank!r}")
    return protocol["placement_reward_tenths"][rank - 1]


def rewards(protocol):
    return tuple(x / 10 for x in protocol["placement_reward_tenths"])


def mean_score(protocol, rows):
    return Fraction(sum(tenths(protocol, row["rank"]) for row in rows), 10 * len(rows))


def interval(values, plan):
    """Bootstrap equal-sized five-tribe clusters, preserving all paired games."""
    means = [sum(v) / len(v) for v in values.values()]
    if len({len(v) for v in values.values()}) != 1:
        raise ValueError("Unequal cluster sizes in the official panel")
    rng = random.Random(plan["seed"])
    n = len(means)
    samples = sorted(sum(rng.choices(means, k=n)) / (10 * n) for _ in range(plan["resamples"]))
    return [samples[round((len(samples) - 1) * p)] for p in (.025, .975)]


def locked_assets(root, protocol, *, verify_banks=False):
    root = Path(root)
    spec = protocol["evaluation"]
    seeds_path = root / spec["seed_manifest"]
    assert sha(seeds_path) == spec["seed_manifest_sha256"]
    seeds = read(seeds_path)
    field = protocol["arena"]
    assets = [read(root / f"banks/{s}.json") for s in ("train", "holdout")]
    for asset, split in zip(assets, ("train", "holdout"), strict=True):
        assert asset["sha256"] == field[f"{split}_bank_sha256"]
        if verify_banks:
            assert sha(asset["bank"]) == asset["sha256"]
    train, holdout = assets
    assert not train["anchors"].keys() & holdout["anchors"].keys()
    assert set(Counter(s["lobby"] for s in seeds).values()) == {spec["games_per_lobby"]}
    assert len(seeds) == len({s["seed"] for s in seeds}) == spec["games"]
    assert all(s["seat"] == s["seed"] % 8 for s in seeds)
    assert not {str(s["seed"]) for s in seeds} & (train["anchors"].keys() | holdout["anchors"].keys())
    assert read(root / "wheel.json")["sha256"] == field["wheel_sha256"]
    return seeds, train, holdout


def check_row(row, spec, anchors):
    assert all(row[k] == spec[k] for k in ("seed", "seat", "lobby"))
    trace = row["warband"]
    assert not any(trace.get(k) for k in ("splices", "repeats", "live_tail_turns", "continued_boards"))
    assert trace["frames"] == len(trace["installed"])
    by_seat = defaultdict(list)
    for frame in trace["installed"]:
        assert anchors[str(frame["donor"])][0] == row["lobby"]
        assert 1 <= frame["tier"] <= 7 and frame["seat"] != row["seat"]
        by_seat[frame["seat"]].append(frame)
    assert len(by_seat) == len({fs[0]["donor"] for fs in by_seat.values()}) == 7
    for fs in by_seat.values():
        assert len({f["donor"] for f in fs}) == len({f["hero"] for f in fs}) == 1
        assert [f["turn"] for f in fs] == list(range(1, len(fs) + 1))
        if len(fs) > 20:
            assert len({(f["tier"], f["power"]) for f in fs[19:]}) == 1


def ledger(root, protocol, directory, checkpoint=None):
    specs, _, holdout = locked_assets(root, protocol)
    e, base = protocol["evaluation"], protocol["baseline"]
    size = e["shard_size"]
    shards = sorted(directory.glob("*.json.gz"))
    names = [f"{i:02}.json.gz" for i in range(len(specs) // size)]
    assert [p.name for p in shards] == names
    expected_sha = checkpoint or base["checkpoint_sha256"]
    hashes, rows, iterations = {}, [], set()
    for index, path in enumerate(shards):
        hashes[path.name] = sha(path)
        with gzip.open(path, "rt") as f:
            data = json.load(f)
        assert data["engine"] == protocol["arena"]["engine"] and data["device"] == "cuda"
        iterations.add(data["iteration"])
        if checkpoint is None:
            assert hashes[path.name] == base["shard_sha256"][path.name]
            assert data["iteration"] == base["iteration"]
        else:
            expected = dict(policy=e["policy"], precision=e["precision"],
                            policy_batch_size=e["policy_batch_size"], workers=e["workers"],
                            checkpoint_sha256=expected_sha, bank_sha256=holdout["sha256"],
                            seed_manifest_sha256=e["seed_manifest_sha256"],
                            wheel_sha256=protocol["arena"]["wheel_sha256"])
            assert data["identity"] == expected
        for row, spec in zip(data["rows"], specs[index * size:(index + 1) * size], strict=True):
            check_row(row, spec, holdout["anchors"])
            reward = tenths(protocol, row["rank"])
            rows.append(dict(spec, rank=row["rank"], score_tenths=reward))
    assert len(iterations) == 1 and len(rows) == e["games"]
    return rows, dict(checkpoint_sha256=expected_sha, iteration=iterations.pop(), shard_sha256=hashes)


def summary(protocol, rows, evidence):
    plan = protocol["evaluation"]["paired_bootstrap"]
    groups = defaultdict(list)
    for row in rows:
        groups[row["lobby"]].append(row["score_tenths"])
    score = mean_score(protocol, rows)
    return dict(evidence, games=len(rows), lobbies=len(groups),
                rank_counts=Counter(r["rank"] for r in rows), hsrl_score=float(score),
                score_exact=str(score), point_total=float(score * len(rows)),
                score_ci95=interval(groups, plan))


def compare(protocol, before, after):
    clusters = defaultdict(list)
    for a, b in zip(before, after, strict=True):
        assert all(a[k] == b[k] for k in ("seed", "seat", "lobby"))
        clusters[a["lobby"]].append(b["score_tenths"] - a["score_tenths"])
    ci = interval(clusters, protocol["evaluation"]["paired_bootstrap"])
    return dict(delta=float(mean_score(protocol, after) - mean_score(protocol, before)),
                delta_ci95=ci, promotion_supported=ci[0] > 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("protocol", type=Path)
    ap.add_argument("arena", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--candidate", type=Path)
    ap.add_argument("--checkpoint-sha256")
    ap.add_argument("--incumbent", type=Path)
    ap.add_argument("--incumbent-sha256")
    a = ap.parse_args()
    assert bool(a.candidate) == bool(a.checkpoint_sha256)
    assert bool(a.incumbent) == bool(a.incumbent_sha256) and (not a.incumbent or a.candidate)
    protocol = read(a.protocol)
    locked_assets(a.arena, protocol, verify_banks=True)
    before, archived = ledger(a.arena, protocol, a.arena / protocol["baseline"]["archive"])
    receipt = dict(protocol_sha256=sha(a.protocol), reward=rewards(protocol),
                   baseline=summary(protocol, before, archived))
    if a.candidate:
        after, evidence = ledger(a.arena, protocol, a.candidate, checkpoint=a.checkpoint_sha256)
        receipt["candidate"] = summary(protocol, after, evidence)
        if a.incumbent:
            incumbent, identity = ledger(a.arena, protocol, a.incumbent, checkpoint=a.incumbent_sha256)
            receipt["incumbent"] = summary(protocol, incumbent, identity)
            receipt["paired_vs_v1_1"] = compare(protocol, before, after)
            before = incumbent
        receipt["paired"] = compare(protocol, before, after)
    else:
        publish(a.out.with_name("baseline-ranks.json"), before)
    publish(a.out, receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
