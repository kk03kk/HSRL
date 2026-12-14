"""T8 paired investment test with separate groups known before the first action."""

import json
import statistics
from collections import Counter
from pathlib import Path

from stats import ci

root = Path(__file__).resolve().parent
names = ("base", "crest", "bridge")
arms = {}
exclude = set()
planned = {}
reference = "d29160ac0f2f78455c15383997f4ca38a5fd50186ecdba316c4aec78107e7789"
for name in names:
    all_seeds = set()
    for lane in range(8):
        data = json.loads((root.parent / (name + "B") / f"pace-{lane}.json").read_bytes())
        assert data["policy"] == reference
        seeds = data["planned"]
        assert planned.setdefault(lane, seeds) == seeds
        assert len(set(seeds)) == 252 and not all_seeds.intersection(seeds)
        all_seeds.update(seeds)
        exclude.update(data["cuts"])
        assert len(data["arms"]) == 2
        for k, group in enumerate(data["arms"]):
            assert set(seeds) - set(data["cuts"]) <= {v["seed"] for v in group} <= set(seeds)
            for v in group:
                key = (name, v["seed"], k)
                assert key not in arms and k == v["mode"]
                arms[key] = v
    assert len(all_seeds) == 2016
assert len(exclude) <= 12
rows = []
for seed in sorted(all_seeds - exclude):
    games = [arms[name, seed, k] for name in names for k in (0, 1)]
    start = games[0]["at"].get("8")
    assert all(r["at"].get("8") == start for r in games)
    if not start or start[1] != 4 or not start[5]:
        continue
    t, _, hp, rem, hammer, _, _, _ = start
    assert all(g["actions"][:t] == games[0]["actions"][:t] for g in games)
    assert all((g["actions"][t] == 3) == bool(i % 2) for i, g in enumerate(games))
    rows.append({"seed": seed, "lobby": games[0]["lobby"], "hp": hp, "rem": rem, "hammer": hammer})


def indicators(r):
    return {
        "gain": -r["rank"],
        "champion": int(r["rank"] == 1),
        "tail": int(r["rank"] >= 7),
        "damage": r["dmg"],
        "t12": int(r["t12"]),
        "t14": int(r["t14"]),
        "buys": r["buys"],
        "six": int(r["six"]),
        "combo": int(r["grade"] == 3),
    }


def delta(m, row, key):
    a, b = (indicators(arms[m, row["seed"], k]) for k in (0, 1))
    return b[key] - a[key]


result = {"excluded": sorted(exclude), "eligible": len(rows), "policy": reference, "groups": {}}
for label, group in (
    ("all", rows),
    ("ready", [r for r in rows if r["hp"] >= 25 and r["rem"] >= 3 and not r["hammer"]]),
    ("low", [r for r in rows if r["hp"] <= 15]),
    ("mech", [r for r in rows if r["lobby"] & 16]),
    ("other", [r for r in rows if not r["lobby"] & 16]),
):
    out = result["groups"][label] = {"n": len(group)}
    if not group:
        continue
    for name in names:
        diff = {
            k: ci(group, lambda r, name=name, k=k: delta(name, r, k)) for k in indicators(games[0])
        }
        relative = {
            k: ci(group, lambda r, name=name, k=k: delta(name, r, k) - delta("base", r, k))
            for k in diff
        }
        out[name] = {"delta": diff, "relative": relative, "outcomes": []}
        for k in (0, 1):
            sub = [arms[name, r["seed"], k] for r in group]
            out[name]["outcomes"].append(
                {
                    "ranks": [sum(r["rank"] == j for r in sub) for j in range(1, 9)],
                    "mean": statistics.mean(r["rank"] for r in sub),
                    "comp": Counter(r["comp"] for r in sub),
                    "winners": Counter(r["comp"] for r in sub if r["rank"] == 1),
                }
            )
        print(
            label,
            len(group),
            name,
            diff["gain"],
            diff["damage"][0],
            diff["champion"][0],
            relative["gain"],
        )
with (root / "comparison.json").open("x") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
