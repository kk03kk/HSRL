"""Compare Direct v2 tracking panels only on shared original seeds, including upgrade timing."""

import argparse
import gzip
import hashlib
import json
import math
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from tools.hsrl_score.paired_lobby import load_panel
else:
    from paired_lobby import load_panel


def read(path):
    return json.loads(path.read_bytes())


def gain_ci(reference, other, seeds):
    """Positive means better mean rank. Each five-tribe combination is a cluster."""
    gain = statistics.mean(reference[s]["rank"] - other[s]["rank"] for s in seeds)
    clusters = defaultdict(float)
    for s in seeds:
        clusters[reference[s]["lobby"]] += reference[s]["rank"] - other[s]["rank"] - gain
    k = len(clusters)
    if k < 2:
        raise ValueError("Need at least two lobbies")
    radius = 1.96 * math.sqrt(k / (k - 1) * sum(z * z for z in clusters.values())) / len(seeds)
    return [round(z, 6) for z in (gain, gain - radius, gain + radius)]


def shared(reference, panels, original):
    common = set(original)
    for rows in panels:
        common.intersection_update(rows)
    if not common:
        raise ValueError("No common starts")
    for s in common:
        for rows in panels:
            if rows[s]["lobby"] != reference[s]["lobby"] or rows[s]["seat"] != s % 8:
                raise ValueError("Different lobby or seat")
    return sorted(common)


def measure(row, board, cards):
    win = row["rank"] == 1
    turn = min((x["turn"] for x in row["rounds"] if x["tier"] >= 5), default=999)
    six = any(x["tier"] >= 6 for x in row["rounds"])
    units = [cards[x["card"] & 65535] for x in row["terminal"]["board"]]
    hammer = any(u["name_zh"] == "硬锤英雄" for u in units)
    valid = board["comp"] != "终局快照待核"
    early = turn <= 10
    retained = early and valid and not hammer and any(u["tier"] in (5, 6) for u in units)
    core = valid and (board.get("evidence") or {}).get("grade") == 3
    return {
        "rank": row["rank"],
        "lobby": row["lobby"],
        "seat": row["seat"],
        "win": win,
        "t8": turn <= 8,
        "t10": early,
        "six": six,
        "top4": row["rank"] <= 4,
        "tail": row["rank"] >= 7,
        "early_win": early and win,
        "six_win": six and win,
        "retained": retained,
        "retained_win": retained and win,
        "combo": core,
        "combo_win": core and win,
        "hammer_win": valid and win and hammer,
        "invalid": not valid,
    }


def summarize(reference, rows, seeds):
    counts = Counter(rows[s]["rank"] for s in seeds)
    ranks = [counts[i] for i in range(1, 9)]
    fields = set(rows[seeds[0]]) - {"seat", "rank", "lobby"}
    mean = statistics.mean(rows[s]["rank"] for s in seeds)
    return dict(
        n=len(seeds),
        ranks=ranks,
        mean=mean,
        score=(4.5 - mean) / 3.5,
        gain=gain_ci(reference, rows, seeds),
        **{key: sum(rows[s][key] for s in seeds) for key in sorted(fields)},
    )


def collect(root, folders, cards_file):
    deck = read(cards_file)["cards"]
    ids = {u["id"]: u for u in deck}
    cards = [ids[u.get("normal") or u["id"]] for u in deck]
    card_hash = hashlib.sha256(cards_file.read_bytes()).hexdigest()
    original = read(root / "package/selection.json")
    assert len(set(original)) == len(original) == 3000
    report, panels, details = {}, {}, []
    signature = None
    for folder in folders:
        d = root / folder
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "frozen.sha256", "receipts.sha256"], cwd=d, check=True
        )
        result = read(d / "results.json")
        assert folder.startswith(("hist", "qual", "selection"))
        assert result["bank"] == "47762f57eec1e7ed59276be3581ec08d2119fddda3e583204bf4e2336ca28620"
        for side in ("a", "b"):
            guide = d / "guides" / side
            meta = read(guide / "summary.json")
            contract, policy, raw = load_panel(d / "scores" / side)
            engine, bank, seeds, precision = contract
            assert engine == "6f6f0c7fbe9ea8aa" and bank == result["bank"]
            assert seeds == meta["seed_manifest"] == result["seed_sha256"]
            assert meta["policy_sha256"] == policy and meta["cards_sha256"] == card_hash
            assert meta["ranks"] == result["ranks"][side]
            assert set(raw) == set(read(d / "scores/paired.json")) and len(raw) == 3000
            sig = (precision, meta["classifier_sha256"], meta["source_sha256"])
            signature = signature or sig
            assert sig == signature
            with gzip.open(guide / "boards.jsonl.gz") as f:
                boards = {int(x["seed"]): x for x in map(json.loads, f)}
            assert set(boards) == set(raw)
            assert all(raw[s]["rank"] == boards[s]["rank"] for s in raw)
            rows = {s: measure(r, boards[s], cards) for s, r in raw.items()}
            label = str(meta["iteration"] if meta["iteration"] is not None else "Mean14")
            if side == "a":
                assert label == "45063"
                if label in panels:
                    assert policy == report[label]["policy"]
                    ref = panels[label]
                    assert all(rows[s] == ref[s] for s in set(rows) & set(ref))
                    continue
            else:
                assert policy == result["policy"] and meta["iteration"] == result["candidate"]
            assert label not in panels
            panels[label] = rows
            report[label] = {
                "folder": folder,
                "side": side,
                "policy": policy,
                "excluded": len(set(original) - set(rows)),
                "full_ranks": meta["ranks"],
                "combos": meta["project_combinations"],
                "comps": meta["comps"],
            }
            detail = (guide / "report.md").read_text().replace("# None 终局", "# Mean14 终局")
            details.append(detail.strip().replace("；", "，"))
    ref = panels["45063"]
    common = shared(ref, list(panels.values()), original)
    assert len({ref[s]["lobby"] for s in common}) == 252
    for label, rows in panels.items():
        for group, bit in (("all", None), ("mech", 16), ("other", 0)):
            subset = [s for s in common if bit is None or ref[s]["lobby"] & 16 == bit]
            report[label][group] = summarize(ref, rows, subset)
    return report, details


def table(report):
    order = sorted(report, key=lambda k: int(k) if k.isdigit() else 10**6)
    n = report["45063"]["all"]["n"]
    lines = [
        "# Direct v2 历史同场比较",
        "",
        (
            f"每个模型原始面板 3,000 局。下表只保留所有模型都完成的 {n:,} 个原始开局，覆盖 252 种大厅。"
            "均名改善为 45063 减该模型，区间按大厅聚类。正数表示该模型领先。多项探索比较未校正。"
        ),
        "",
        "| 模型 | 均名 | 改善与 95% 区间 | Score | 冠军 | 前二 | 末二 | 最迟 T8 到五 | 最迟 T10 到五 | 曾到六 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in order:
        r = report[k]["all"]
        g, lo, hi = r["gain"]
        diff = "参照" if k == "45063" else f"{g:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        lines.append(
            f"| {k} | {r['mean']:.3f} | {diff} | {r['score']:+.4f} | {r['win'] / n:.2%} | "
            f"{sum(r['ranks'][:2]) / n:.2%} | {r['tail'] / n:.2%} | {r['t8'] / n:.2%} | "
            f"{r['t10'] / n:.2%} | {r['six'] / n:.2%} |"
        )
    lines.extend(
        [
            "",
            "## 争冠与终盘",
            "",
            (
                "下表单位为局。早升指最迟 T10 升五。留高本指早升且有效终盘有五六本随从、无硬锤英雄。"
                "组合取攻略证据等级 3，不能证明操作熟练。各列可能重叠。"
            ),
            "",
            "| 模型 | 冠军 | 早升冠军 | 上六冠军 | 留高本局 / 冠军 | 组合局 / 冠军 | 终盘含硬锤冠军 | 无机械均名 | 无机械冠军 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k in order:
        r, other = report[k]["all"], report[k]["other"]
        lines.append(
            f"| {k} | {r['win']} | {r['early_win']} | {r['six_win']} | "
            f"{r['retained']} / {r['retained_win']} | {r['combo']} / {r['combo_win']} | "
            f"{r['hammer_win']} | {other['mean']:.3f} | {other['win']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cards", type=Path)
    p.add_argument("folders", nargs="+")
    a = p.parse_args()
    data, details = collect(a.root, a.folders, a.cards)
    Path("summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    Path("comparison.md").write_text(table(data) + "\n")
    Path("panels.md").write_text("\n\n".join(details) + "\n")
