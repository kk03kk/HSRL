"""Produce same-seed distributions for v4, v5, v6 and the frozen human sample."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from build_bank import quantiles, write_json


ROOT = Path.cwd()
PCTS = [10, 25, 50, 75, 90]
TURNS = range(1, 25)
MECHANISMS = ("shields_lost", "venom_kills", "deathrattles", "summons", "reborns")
VARIANTS = ("v4", "v5", "v6")


def read(path):
    return json.loads(path.read_bytes())


def load_runs(directory, specs):
    rows = {}
    engines, devices = set(), set()
    for f in sorted(directory.glob("*.json.gz")):
        with gzip.open(f, "rt") as stream:
            part = json.load(stream)
        assert part["iteration"] == 1880
        engines.add(part["engine"])
        devices.add(part.get("device", "cuda"))
        for r in part["rows"]:
            assert r["seed"] not in rows
            rows[r["seed"]] = r
    assert len(engines) == len(devices) == 1 and len(rows) == len(specs) == 2016
    assert all((rows[s["seed"]]["lobby"], rows[s["seed"]]["seat"]) ==
               (s["lobby"], s["seat"]) for s in specs)
    return [rows[s["seed"]] for s in specs], engines.pop(), devices.pop()


def describe(xs):
    return {"n": len(xs), "q": quantiles(xs)}


def outcome(items):
    wins = Counter(c["outcome"] for c in items)
    losses = [c["damage"] for c in items if c["outcome"] == "loss"]
    mechanics = [c["mechanism"] for c in items if c.get("mechanism") is not None]
    return dict(n=len(items), win=wins["win"], loss=wins["loss"], tie=wins["tie"],
                loss_damage_mean=round(float(np.mean(losses)), 3) if losses else None,
                mechanism_n=len(mechanics),
                mechanisms={k: sum(c[k] > 0 for c in mechanics) for k in MECHANISMS})


def field(rows, human, anchors=None):
    own, faced, fights, ghosts, duels, availability = (defaultdict(list) for _ in range(6))
    exits, tail = Counter(), Counter()
    max_lobby_turn = 0
    for r in rows:
        previous = None
        trace = r["warband"]
        installed = defaultdict(dict)
        for entry in trace["installed"] + trace.get("continued_boards", []):
            assert entry["seat"] not in installed[entry["turn"]]
            installed[entry["turn"]][entry["seat"]] = entry
        max_lobby_turn = max(max_lobby_turn, *installed)
        for rd in r["rounds"]:
            own[rd["turn"]].append(rd["attack"] + rd["health"])
        for c in trace["focal_combats"]:
            t, seat = c["turn"], c["opponent"]
            if seat is None:
                ghosts[t].append(c)
                previous = None
                continue
            opp = installed[t][seat]
            p = opp["power"]
            if anchors is not None and t > anchors[str(opp["donor"])][2]:
                tail[t] += 1
            faced[t].append(p)
            fights[t].append(c)
            if t in human:
                q = human[t]["q"]
                availability[t].append(0 if p < q[1] else 2 if p > q[3] else 1)
            if previous:
                recent_turn, recent_seat, recent_power = previous
                if recent_turn == t - 1 and recent_seat == seat and len(installed[t]) == len(installed[t - 1]) == 1:
                    duels[t].append((p + 1) / (recent_power + 1))
            previous = t, seat, p
        if r["rank"] != 1 and trace["focal_combats"]:
            exits[trace["focal_combats"][-1]["turn"]] += 1
    rank = Counter(r["rank"] for r in rows)
    return dict(
        games=len(rows), outcomes=rank, rank=float(np.mean([r["rank"] for r in rows])),
        max_lobby_turn=max_lobby_turn,
        own={t: describe(own[t]) for t in TURNS}, faced={t: describe(faced[t]) for t in TURNS},
        pressure={t: outcome(fights[t]) for t in TURNS}, ghosts={t: len(ghosts[t]) for t in TURNS},
        human_band={t: [availability[t].count(i) for i in range(3)] for t in human},
        phase_pressure={f"{low}-{high}": outcome([item for t in range(low, high + 1) for item in fights[t]])
                        for low, high in ((1, 7), (8, 10), (11, 14), (15, 20))},
        duels={t: describe(xs) | {"halves": sum(x <= .5 for x in xs)} for t, xs in sorted(duels.items())},
        exits={t: exits[t] for t in TURNS}, tail_fights={t: tail[t] for t in TURNS},
    )


def verify_installs(rows, holdout):
    wanted = defaultdict(set)
    for r in rows:
        for x in r["warband"]["installed"]:
            wanted[x["donor"]].add(min(x["turn"], 20))
    seen = {}
    with Path(holdout["bank"]).open("rb") as f:
        next(f)
        for line in f:
            track = json.loads(line)
            for t in wanted.get(track["seed"], []):
                frame = track["frames"][t - 1]
                seen[track["seed"], t] = (frame["tier"], sum(m["atk"] + m["hp"] for m in frame["board"]))
    for r in rows:
        for x in r["warband"]["installed"]:
            assert seen[x["donor"], min(x["turn"], 20)] == (x["tier"], x["power"])
    return {"distinct_frames_verified": len(seen), "installs_verified":
            sum(len(r["warband"]["installed"]) for r in rows)}


def cell(row):
    return f"{row['n']:,} · " + "/".join(f"{x:,.2f}".rstrip("0").rstrip(".") for x in row["q"]) if row["n"] else "—"


def table(headers, matrix):
    line = lambda row: "| " + " | ".join(map(str, row)) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(r) for r in matrix)])


def main():
    specs = read(ROOT / "bank-seeds.json")
    roots = {k: ROOT.parent / f"37.2-firestone-{k}{'-prep' if k == 'v4' else ''}-20261203"
             / f"evaluation/bank/{k}-1880" for k in ("v4", "v5")}
    roots["v6"] = ROOT / ("evaluation" if len(list((ROOT / "evaluation").glob("*.json.gz"))) == 8
                          else "evaluation-cpu")
    existing = read(ROOT / "human-reference.json")
    reference = defaultdict(list)
    for xs in existing["panels"].values():
        for r in xs:
            reference[r["turn"]].append(r["power"])
    assert len(reference) == 16 and sum(map(len, reference.values())) == 1775
    human = {t: describe(xs) for t, xs in reference.items()}
    train, holdout = (read(ROOT / f"banks/{k}.json") for k in ("train", "holdout"))
    inventory = {k: {t: bank["turns"][str(min(t, 20))] for t in TURNS}
                 for k, bank in (("train", train), ("holdout", holdout))}
    result = dict(inventory=inventory, human=human, fields={})
    for name, directory in roots.items():
        rows, engine, device = load_runs(directory, specs)
        if name == "v6":
            result["install_validation"] = verify_installs(rows, holdout)
        result["fields"][name] = {"engine": engine, "device": device} | field(
            rows, human, holdout["anchors"] if name == "v6" else None)
    speed = ROOT / "performance.json"
    performance = read(speed if speed.is_file() else ROOT / "performance-cpu.json")
    rates = {k: float(np.mean([r["decisions_per_second"] for r in xs]))
             for k, xs in performance["rates"].items()}
    result["performance"] = {"details": performance, "mean_decisions_per_second": rates,
                             "ratio": rates["v6"] / rates["v4"], "floor_passed": rates["v6"] >= .9 * rates["v4"]}
    write_json(ROOT / "qualification.json", result)
    report = ["# 下一代七席战团库逐回合对照",
              "每格为 **盘面数 · P10/P25/P50/P75/P90**。攻血为开战前总攻击加总生命。"
              " 实遇仅计 V1.1 实际交手的活对手。三个场地各使用同一批 2,016 局和第 1880 轮模型。"
              " 真人为已冻结的 72 个火石单排原局，合并上传者和可见活对手。",
              "评测设备为 " + "、".join(f"{k} {result['fields'][k]['device']}" for k in VARIANTS) + "。",
              "## v6 下的模型自身、库存、实遇及真人",
              table(["回合", "V1.1 自身", "v6 训练库存", "v6 留出库存", "v6 实遇", "火石真人"], [
                  [f"T{t}", cell(result["fields"]["v6"]["own"][t]), cell(inventory["train"][t]),
                   cell(inventory["holdout"][t]), cell(result["fields"]["v6"]["faced"][t]),
                   cell(human.get(t, {"n": 0}))] for t in TURNS]),
              "T21 起库存栏列出同一份 T20 终盘的复用分布。",
              "## 三场实际交战压力",
              table(["回合", "v4 实遇", "v5 实遇", "v6 实遇", "v6 胜/负/平", "v6 败仗平均掉血", "v6 实遇合成尾帧"], [
                  [f"T{t}", *(cell(result["fields"][k]["faced"][t]) for k in VARIANTS),
                   "/".join(str(result["fields"]["v6"]["pressure"][t][k]) for k in ("win", "loss", "tie")),
                   result["fields"]["v6"]["pressure"][t]["loss_damage_mean"] or "—",
                   result["fields"]["v6"]["tail_fights"][t]] for t in TURNS]),
              "## 同一模型在三个场地的自身分布",
              table(["回合", "v4 V1.1 自身", "v5 V1.1 自身", "v6 V1.1 自身", "火石真人"], [
                  [f"T{t}", *(cell(result["fields"][k]["own"][t]) for k in VARIANTS),
                   cell(human.get(t, {"n": 0}))] for t in TURNS])]
    (ROOT / "逐回合对照.md").write_text("\n\n".join(report) + "\n", encoding="utf8")
    print("performance", result["performance"]["ratio"], "ranks", {k: f["rank"] for k, f in result["fields"].items()})


if __name__ == "__main__":
    main()
