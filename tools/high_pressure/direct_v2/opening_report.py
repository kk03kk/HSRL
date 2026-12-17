"""Report paired games when a policy can abstain and untouched rows are reused."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def checked(folder, name):
    content = (folder / name).read_bytes()
    receipt = (folder / "receipts.sha256").read_text(encoding="utf8").splitlines()
    if receipt.count(f"{hashlib.sha256(content).hexdigest()}  {name}") != 1:
        raise ValueError(f"bad receipt: {name}")
    return content


def pairs(shards, reserved):
    """Return one row per original start. Missing alternative outcomes are not ties."""
    assigned, lost, result = set(), set(), []
    for shard in shards:
        keys, cuts = map(lambda k: list(map(str, shard[k])), ("keys", "cuts"))
        current = set(keys + cuts)
        if assigned & current or len(current) != len(keys) + len(cuts):
            raise ValueError("duplicate or overlapping seeds")
        assigned.update(current)
        lost.update(cuts)
        base, new, decisions = (shard[k] for k in ("base", "changes", "checked"))
        if set(base) != set(keys) or not decisions.keys() <= base.keys():
            raise ValueError("bad selection coverage")
        if set(new) != {k for k, d in decisions.items() if d["q"] != 1}:
            raise ValueError("missing or extra changed games")
        for k in keys:
            old = base[k]
            alt = new.get(k, old)
            if old["lobby"] != alt["lobby"] or not all(1 <= r["rank"] <= 8 for r in (old, alt)):
                raise ValueError("unpaired outcomes")
            decision = decisions.get(k)
            if decision is not None and (decision["t"] not in (3, 4, 5) or
                                         decision["pre"][-1] != 1):
                raise ValueError("invalid opening decision")
            result.append((old, alt, decision))
    if assigned != set(map(str, reserved)) or len(assigned) != len(reserved) or not result:
        raise ValueError("incomplete panel")
    return result, len(lost)


def contrast(a, b, halls):
    """Difference in means with a cluster-robust normal interval by lobby."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) != len(halls) or not len(x):
        raise ValueError("not paired")
    delta = y - x
    unique, idx = np.unique(halls, return_inverse=True)
    n = len(unique)
    if n < 2:
        return float(delta.mean()), None
    sums = np.bincount(idx.ravel(), weights=delta - delta.mean())
    half = 1.96 * np.linalg.norm(sums) / len(x) * np.sqrt(n / (n - 1))
    return float(delta.mean()), float(half)


def metrics(rows):
    get = {
        "均名": lambda r: r["rank"],
        "冠军率 (%)": lambda r: 100 * (r["rank"] == 1),
        "前四率 (%)": lambda r: 100 * (r["rank"] <= 4),
        "末二率 (%)": lambda r: 100 * (r["rank"] >= 7),
        "T3–5 刷新花费": lambda r: r["roll"],
        "T3–5 购买次数": lambda r: r["buy"],
        "T3–5 回合末剩金合计": lambda r: r["gold"],
        "T6 总攻血": lambda r: r["power"].get("6", 0),
        "T7 血甲": lambda r: r["hp"].get("7", 0),
        "最迟 T10 到五 (%)": lambda r: 100 * (max(r["tier"].values(), default=0) >= 5),
    }
    if not rows:
        return ["没有符合条件的对局。"]
    halls = [x["lobby"] for x, _, _ in rows]
    out = ["|指标|原生|候选|候选减原生及约 95% 区间|", "|---|---:|---:|---:|"]
    for name, fn in get.items():
        a, b = zip(*((fn(x), fn(y)) for x, y, _ in rows))
        diff, half = contrast(a, b, halls)
        ci = "未估计" if half is None else f"[{diff-half:+.3f}, {diff+half:+.3f}]"
        out.append(f"|{name}|{np.mean(a):.3f}|{np.mean(b):.3f}|{diff:+.3f} {ci}|")
    out.extend(["", "|策略|一至八名|", "|---|---|"])
    for i, label in enumerate(["原生", "候选"]):
        ranks = Counter(row[i]["rank"] for row in rows)
        out.append(f"|{label}|" + " / ".join(str(ranks[j]) for j in range(1, 9)) + "|")
    return out


def families(records):
    out = ["|主分类|局数|占比|前二|冠军|类内前二率|类内冠军率|", "|---|---:|---:|---:|---:|---:|---:|"]
    for family, n in Counter(r["family"] for r in records).most_common():
        ranks = [r["rank"] for r in records if r["family"] == family]
        two, win = sum(p <= 2 for p in ranks), ranks.count(1)
        out.append(f"|{family}|{n}|{n/len(records):.2%}|{two}|{win}|{two/n:.2%}|{win/n:.2%}|")
    return out


def report(folder, lanes=16):
    reserved = json.loads((folder / "reserved.json").read_bytes())
    shards = [json.loads(gzip.decompress(checked(folder, f"out-{i}.json.gz"))) for i in range(lanes)]
    all_rows, lost = pairs(shards, reserved)
    changed = [r for r in all_rows if r[2] is not None and r[2]["q"] != 1]
    eligible = sum(r[2] is not None for r in all_rows)
    out = [f"计划 {len(reserved)} 局，成对剔除 {lost} 局。出现机会 {eligible} 局，改选 {len(changed)} 局。"
           "未改选时复用原生对局。按大厅聚类，各项区间单独解释。均名越低越好。"
           "未到 T6、T7 分别记零攻血、零血甲。", ""]
    for title, group in [("全部", all_rows), ("改选", changed),
                         ("改选且有机械", [r for r in changed if r[0]["lobby"] & 16]),
                         ("改选且无机械", [r for r in changed if not r[0]["lobby"] & 16])]:
        out.extend([f"### {title} · {len(group)} 对", "", *metrics(group), ""])
    for i, label in enumerate(["原生", "候选"]):
        out.extend([f"### {label}终盘", "", *families([r[i] for r in all_rows]), ""])
    return "\n".join(out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(report(parser.parse_args().folder))
