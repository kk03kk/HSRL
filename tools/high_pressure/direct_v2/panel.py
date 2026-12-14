"""Score paired starts against an immutable reference. No training or submission here."""

import gzip
import json
import math
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

n, v = (Path(os.environ[k]) for k in ("N", "V"))
sys.path.insert(0, str(n))
from bind import check, read, save, sha
from lobby_course import mask
from paired_lobby import load_panel
from research_cycle import panel

d = Path(os.environ["SLURM_SUBMIT_DIR"])
out = d / "scores"
plan = read(d / "plan.json")
phase = plan["phase"]
reference = n / "sKit14"


def resolve():
    target = Path(plan["target"])
    if phase in ("final", "control"):
        subprocess.run(["sha256sum", "--quiet", "-c", "receipts.sha256"], cwd=target, check=True)
        target = Path(read(target / "selected.json")["target"])
    subprocess.run(["sha256sum", "--quiet", "-c", "verified.sha256"], cwd=target, check=True)
    return target


def setup():
    candidate = resolve()
    out.mkdir()
    seedfile = n / "pair0/paired.json" if phase == "legacy" else v / "package" / (phase + ".json")
    assert len(set(read(seedfile))) == 3000
    for side, path in (("a", reference), ("b", candidate)):
        m, b = check(path)
        r = read(candidate / "release.json")
        if phase in ("legacy", "control"):
            r["arena"] = read(n / "sEntry13/release.json")["arena"]
            r["artifacts"] = r["arena"]["pool_root"]
        a = r["arena"]
        assert a["replay_seats"] == 7 and r["evaluation"]["course_size"] == 10
        assert a["engine"] == read(Path(os.environ["EVAL_RT"]) / "wheel.json")["engine"]
        assert (n.parent / "tier" / a["runtime"]).resolve() == Path(os.environ["EVAL_RT"]).resolve()
        assert sha(n.parent / "tier" / r["artifacts"] / a["holdout"]) == a["holdout_bank_sha256"]
        assert a["train_bank_sha256"] != a["holdout_bank_sha256"]
        r.update(m, purpose="Paired " + phase + " vs 45063")
        r["policy"].update(b)
        r["evaluation"].update(
            seeds=str(seedfile),
            seed_manifest=str(seedfile),
            seeds_sha256=sha(seedfile),
            seed_manifest_sha256=sha(seedfile),
        )
        save(out / (side + ".json"), r)


def ci(pairs, k):
    diff = [b[k] - a[k] for a, b in pairs]
    avg = statistics.mean(diff)
    by = defaultdict(float)
    for (a, b), z in zip(pairs, diff, strict=True):
        by[a["lobby"]] += z - avg
    n_halls = len(by)
    se = math.sqrt(n_halls / (n_halls - 1) * sum(t * t for t in by.values())) / len(diff)
    return [round(v, 6) for v in (avg, avg - 1.96 * se, avg + 1.96 * se)]


def analyze(folder, guides, before, after):
    r = read(folder / "b.json")
    spec = {
        "n": 3000,
        "reference": before["iteration"],
        "reference_sha256": before["policy_sha256"],
        "seeds": r["evaluation"]["seeds"],
        "seeds_sha256": r["evaluation"]["seeds_sha256"],
    }
    ranks = panel(folder, spec, after, r["arena"]["holdout_bank_sha256"], r["arena"]["engine"])
    both = []
    for side, ep in (("a", before), ("b", after)):
        key, h, records = load_panel(folder / side)
        assert len(records) == 3000 and h == ep["policy_sha256"]
        meta = read(guides / side / "summary.json")
        assert meta["ranks"] == ranks[side] and meta["policy_sha256"] == h
        assert meta["seed_manifest"] == key[2] and key[0] == r["arena"]["engine"]
        assert meta["source_sha256"] == sha(d / "hsreplay_s15_20261213.json")
        with gzip.open(guides / side / "boards.jsonl.gz") as f:
            boards = {int(z["seed"]): z for z in map(json.loads, f)}
        assert len(boards) == 3000
        arm = {}
        for row in records.values():
            s = int(row["seed"])
            z = boards[s]
            assert row["seat"] == s % 8 and row["lobby"] == mask(s, 10) and row["rank"] == z["rank"]
            first = min((t["turn"] for t in row["rounds"] if t["tier"] >= 5), default=999)
            six = any(t["tier"] >= 6 for t in row["rounds"])
            rank = row["rank"]
            arm[s] = {
                "lobby": row["lobby"],
                "gain": -rank,
                "win": int(rank == 1),
                "tail": int(rank >= 7),
                "top4": int(rank <= 4),
                "t7": int(first <= 7),
                "t8": int(first <= 8),
                "t10": int(first <= 10),
                "six": int(six),
                "high_win": int(rank == 1 and first < 999),
                "six_win": int(rank == 1 and six),
                "early_win": int(rank == 1 and first <= 10),
                "combo": int((z.get("evidence") or {}).get("grade") == 3),
            }
        both.append(arm)
    a, b = both
    assert set(a) == set(b)
    result = {
        "candidate": after["iteration"],
        "policy": after["policy_sha256"],
        "ranks": ranks,
        "seed_sha256": sha(folder / "paired.json"),
        "bank": r["arena"]["holdout_bank_sha256"],
    }
    for name, bit in (("all", None), ("mech", 16), ("other", 0)):
        pairs = [(a[s], b[s]) for s in a if bit is None or (a[s]["lobby"] & 16) == bit]
        result[name] = {
            k: {"delta": ci(pairs, k), "totals": [sum(p[i][k] for p in pairs) for i in (0, 1)]}
            for k in pairs[0][0]
            if k != "lobby"
        }
        result[name]["n"] = len(pairs)
    return result


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        setup()
    elif sys.argv[1] == "audit":
        t = resolve()
        result = analyze(
            out, d / "guides", read(reference / "endpoint.json"), read(t / "endpoint.json")
        )
        result["target"] = str(t)
        save(d / "results.json", result)
        print("PANEL_OK", phase, result["ranks"], result["all"]["gain"]["delta"])
    else:
        raise ValueError(sys.argv[1])
