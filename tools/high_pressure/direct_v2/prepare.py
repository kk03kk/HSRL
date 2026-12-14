"""Assemble independent train/holdout contracts, verify every donor, reserve benchmark IDs."""

import gzip
import json
import os
import sys
from pathlib import Path

import taverngym as tg
from taverngym._core import WarbandBank

v = Path(os.environ["V"])
n = Path(os.environ["N"])
sys.path.insert(0, str(n))
from bind import check, read, rel, save, sha, x
from lobby_course import mask

p = Path(__file__).resolve().parent
rt = v / "build/candidate/runtime"
wheel = read(rt / "wheel.json")
assert tg.build_info()["source_hash"] == wheel["engine"] and tg.build_is_current(rt / "source")
assert sha(Path(tg.build_info()["file"])) == wheel["native_sha256"]
assert any(tg.Game(372214, tg.hsrl_config_json()).legal_mask(0))
assert sha(rt / "source/crates/taverngym/data/cards-37.2.json") == sha(
    x / "tier/crates/taverngym/data/cards-37.2.json"
)
parent, policy = check(n / "sKit14")
assert parent["iteration"] == 45063
assert policy["sha256"] == "d29160ac0f2f78455c15383997f4ca38a5fd50186ecdba316c4aec78107e7789"
with gzip.open(v / "clean/clean.gz") as stream:
    raw = list(map(json.loads, stream))
ids = {o: i + 1 for i, o in enumerate(sorted({r["origin"] for r in raw}))}
lookup = {(r["turn"], ids[r["origin"]], r["role"]): r for r in raw}
assert len(lookup) == len(raw)
roles = {ids[o]: sp for o, sp in read(v / "clean/sources.json").items() if o in ids}
with gzip.open(x / "raw.gz") as stream:
    old_ids = {r["origin"]: r["split"] for r in map(json.loads, stream)}
assert all(old_ids.get(o, roles[j]) == roles[j] for o, j in ids.items())
hold = v / "holdoutB/pool/neutral.jsonl"
eligible = {}
for curve in ("base", "crest", "bridge"):
    output = p / curve
    pools = output / "pools"
    pools.mkdir(parents=True)
    manifest = {"splits": {}}
    sources = []
    for sp, src in (("train", v / "trainB/pool" / (curve + ".jsonl")), ("holdout", hold)):
        WarbandBank(str(src))
        trace = read(src.parent / "trace.json")
        turns, origins, seen = {}, set(), set()
        with src.open() as stream:
            header = json.loads(next(stream))
            assert len(header["ranges"]) == 16 and not header["finale_rank_lock"]
            if sp == "train":
                manifest["ranges"] = header["ranges"]
            for line, (t, actual, i, role) in zip(stream, trace, strict=True):
                row = json.loads(line)
                assert roles[i] == sp and row["turn"] == t
                assert actual == t or (t == 16 and actual == 15 and row["tier"] >= 5)
                assert row["seed"] == 2 * i + int(role == "opponent")
                assert (t, row["seed"]) not in seen and row["draw_weight"] > 0
                seen.add((t, row["seed"]))
                old = lookup[actual, i, role]
                assert row["tier"] == old["tier"]
                assert all(
                    all(a[k] == b[k] for k in ("card", "atk", "hp"))
                    for a, b in zip(old["board"], row["board"], strict=True)
                )
                origins.add(i)
                turns.setdefault(t, {"provenance": []})["provenance"].append({"seed": row["seed"]})
        assert len(turns) == 16
        sources.append(origins)
        eligible[sp] = len(origins)
        manifest["splits"][sp] = {"sha256": sha(src), "origins": len(origins), "turns": turns}
        (pools / (sp + ".jsonl")).symlink_to(src)
    manifest["origin_overlap"] = len(sources[0] & sources[1])
    assert not manifest["origin_overlap"]
    save(pools / "manifest.json", manifest)
    r = read(n / "sAnchor13/release.json")
    a = r["arena"]
    bank = rel(output)
    a.update(
        engine=wheel["engine"],
        runtime=rel(rt),
        pool_root=bank,
        wheel_sha256=wheel["sha256"],
        native_sha256=wheel["native_sha256"],
        pool_manifest_sha256=sha(pools / "manifest.json"),
        ranges=manifest["ranges"],
        train_bank_sha256=sha(pools / "train.jsonl"),
        holdout_bank_sha256=sha(hold),
        reference_power="Direct v2 " + curve,
    )
    assert r["training"]["lobby_course"]["size"] == r["evaluation"]["course_size"] == 10
    save(output / "arena.json", a)
    print(curve, eligible, a["train_bank_sha256"], a["holdout_bank_sha256"])

protected = set()
for f in [
    *n.glob("*Eval*/seeds.json"),
    n / "threeStage14/seeds.json",
    n / "unseen.json",
    x / "bound-base/fresh.json",
    *n.glob("*/paired.json"),
]:
    protected.update(read(f))
for sub in ("linkPool14", "liftPool14b"):
    for part in ("train", "dev"):
        protected.update(r["seed"] for r in read(n / sub / (part + ".json")))
all_new = []
for i, title in enumerate(("selection", "final", "control", "pilot")):
    start = 7153722220000000000 + i * 100000000000
    seeds = list(range(start, start + 3000))
    assert len({mask(s, 10) for s in seeds}) == 252
    assert not set(seeds) & protected
    all_new.extend(seeds)
    save(p / (title + ".json"), seeds)
assert len(set(all_new)) == 12000
save(p / "protected.json", all_new + read(n / "pair0/paired.json"))
print("MANIFEST_OK")
