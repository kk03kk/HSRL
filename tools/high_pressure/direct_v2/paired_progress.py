"""Extend a verified Direct V2 paired report with power, formation and conversion."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np


def checked(folder, name):
    receipt = (folder / "receipts.sha256").read_text().splitlines()
    data = (folder / name).read_bytes()
    if receipt.count(f"{hashlib.sha256(data).hexdigest()}  {name}") != 1:
        raise ValueError(f"bad receipt for {name}")
    return data


def check_panel(summary, results, side):
    if summary["panel"] != side or summary["seed_manifest"] != results["seed_sha256"]:
        raise ValueError("mismatched side or seed manifest")
    if summary["bank_sha256"] != results["bank"]:
        raise ValueError("wrong bank")
    if summary["ranks"] != results["ranks"][side]:
        raise ValueError("mismatched ranks")
    if side == "b" and (summary["iteration"], summary["policy_sha256"]) != (
            results["candidate"], results["policy"]):
        raise ValueError("wrong candidate policy")


PATH_LABELS = (
    "进入 T12", "最迟 T12 到五", "最迟 T10 到五且进入 T12",
    "夺冠 · 未到五", "夺冠 · 到五后不足两轮", "夺冠 · 到五后至少两轮",
    "其中组合命中且终盘无硬锤",
)

CORE_LABELS = (
    "终盘攻略组合含五六本核心", "终盘组合含五六本核心并夺冠",
    "最迟 T10 到五且终盘组合含五六本核心",
    "最迟 T10 到五且终盘组合含五六本核心并夺冠",
)


def high_names(catalog, expected_sha256):
    """Only resolve board names against the exact catalog used by the classifier."""
    if hashlib.sha256(catalog).hexdigest() != expected_sha256:
        return None
    tiers = {}
    for card in json.loads(catalog)["cards"]:
        if card["kind"] == "minion" and not card["normal"]:
            tiers.setdefault(card["name_zh"], set()).add(card["tier"])
    return {name for name, levels in tiers.items() if levels <= {5, 6}}


def core_flags(row, names, first):
    if names is None:
        return ()
    evidence = row["evidence"]
    held = {m[0] for m in row["board"]}
    hit = (row["comp"] != "终局快照待核" and evidence.get("grade", 0) >= 2
           and bool(held & names & set(evidence.get("core", ()))))
    early = hit and first <= 10
    return hit, hit and row["rank"] == 1, early, early and row["rank"] == 1


def path_flags(rank, rounds, formed, hammer):
    """Use all games as denominator, including deaths before the turn of interest."""
    if any(t != i for i, (t, *_) in enumerate(rounds, 1)):
        raise ValueError("nonconsecutive turns")
    first = next((t for t, tier, *_ in rounds if tier >= 5), None)
    reached = len(rounds) >= 12
    won = rank == 1
    late = won and first is not None and len(rounds) - first >= 2
    return (
        reached, first is not None and first <= 12,
        reached and first is not None and first <= 10,
        won and first is None, won and first is not None and not late, late,
        late and formed and not hammer,
    )


def read_side(root, review, name, side):
    folder = root / name
    summary = json.loads(checked(folder, f"guides/{side}/summary.json"))
    results = json.loads(checked(folder, "results.json"))
    check_panel(summary, results, side)
    catalog = Path(__file__).resolve().parents[3] / "crates/taverngym/data/cards-37.2.json"
    names = high_names(catalog.read_bytes(), summary["cards_sha256"]) if catalog.exists() else None
    boards = {}
    for line in gzip.decompress(checked(folder, f"guides/{side}/boards.jsonl.gz")).splitlines():
        row = json.loads(line)
        seed = int(row["seed"])
        if seed in boards:
            raise ValueError("duplicate board")
        boards[seed] = row
    rows = {}
    for line in gzip.decompress(checked(root / review, name + side + ".gz")).splitlines():
        seed, rank, lobby, rounds = json.loads(line)
        row = boards.pop(seed)
        if rank != row["rank"] or not 1 <= rank <= 8 or not rounds:
            raise ValueError("bad rank or missing history")
        power = {t: a + h for t, _, a, h in rounds}
        if len(power) != len(rounds):
            raise ValueError("duplicate turn")
        first = min((t for t, tier, *_ in rounds if tier >= 5), default=999)
        valid = row["comp"] != "终局快照待核"
        formed = valid and row["evidence"].get("grade", 0) >= 2
        hammer = valid and any(m[0] == "硬锤英雄" for m in row["board"])
        rows[seed] = (lobby, power, (rank, rank == 1, rank >= 7, first <= 10,
                      first <= 10 and rank == 1, rounds[-1][1] <= 4,
                      hammer, formed, formed and first < 999 and rank == 1,
                      formed and not hammer, not valid, *path_flags(rank, rounds, formed, hammer),
                      *core_flags(row, names, first)))
    if boards or not rows or np.bincount([x[2][0] for x in rows.values()], minlength=9)[1:].tolist() != results["ranks"][side]:
        raise ValueError("incomplete ranks")
    identity = tuple(summary[k] for k in (
        "iteration", "policy_sha256", "bank_sha256", "classifier_sha256",
        "guide_version", "cards_sha256", "source_sha256",
    ))
    return identity, rows


def cumulative_ranks(before, after, lobbies):
    """Paired changes in P(rank <= k). One family of seven per panel."""
    a, b, halls = map(np.asarray, (before, after, lobbies))
    if a.ndim != 1 or a.shape != b.shape or a.shape != halls.shape or not a.size:
        raise ValueError("unpaired ranks or lobbies")
    if not all(np.isin(x, np.arange(1, 9)).all() for x in (a, b)):
        raise ValueError("invalid rank")
    thresholds = np.arange(1, 8)
    delta = (b[:, None] <= thresholds).astype(int) - (a[:, None] <= thresholds)
    # Each place gained crosses one threshold, including transitions into first.
    if not np.array_equal(delta.sum(axis=1), a.astype(int) - b.astype(int)):
        raise ValueError("inconsistent rank deltas")
    groups, index = np.unique(halls, return_inverse=True)
    if len(groups) < 2:
        raise ValueError("insufficient lobby clusters")
    sums = np.zeros((len(groups), 7))
    mean = delta.mean(axis=0)
    np.add.at(sums, index.ravel(), delta - mean)
    se = np.linalg.norm(sums, axis=0) / len(a) * np.sqrt(len(groups) / (len(groups) - 1))
    half = NormalDist().inv_cdf(1 - .05 / (2 * len(thresholds))) * se
    return delta.sum(axis=0), mean, mean - half, mean + half


def power_change(x, y, draws):
    """Difference of medians among pairs reaching a turn. Shared lobby resamples."""
    common = np.isfinite(x) & np.isfinite(y)
    if not common.any():
        return "0|—|—|—"
    def med(a):
        return np.median(a[common])
    def bootstrap(a):
        order = np.flatnonzero(common)
        order = order[np.argsort(a[order])]
        counts = draws[:, order].cumsum(axis=1, dtype=np.int32)
        n = counts[:, -1:]
        lo = (counts >= (n + 1) // 2).argmax(axis=1)
        hi = (counts >= n // 2 + 1).argmax(axis=1)
        return np.where(n[:, 0] > 0, (a[order[lo]] + a[order[hi]]) / 2, np.nan)
    delta = bootstrap(y) - bootstrap(x)
    low, high = np.nanpercentile(delta, [2.5, 97.5])
    return f"{common.sum()}|{med(x):.1f}|{med(y):.1f}|{med(y)-med(x):+.1f} [{low:.1f}, {high:.1f}]"


def report(root, review, name, extra=None):
    (left, a), (right, b) = [read_side(root, review, name, s) for s in "ab"]
    if left[2:] != right[2:]:
        raise ValueError("different rules")
    old, new = left[0], right[0]
    if extra:
        for side, identity, rows in (("a", left, a), ("b", right, b)):
            other, supplement = read_side(Path(extra[0]), *extra[1:], side)
            if other != identity or rows.keys() & supplement.keys():
                raise ValueError("different models, rules or overlapping seeds")
            rows.update(supplement)
        name += " + " + extra[2]
    if a.keys() != b.keys() or any(a[k][0] != b[k][0] for k in a):
        raise ValueError("unpaired games")
    out = [f"## {name} · {old} → {new}", "",
           "战力为招募结束总攻血，不含战斗触发。到达列给出各自局数和中位数。共同到达列只比较双方都走到该回合的局。",
           "攻略组合命中要求主分类证据等级至少 2，不能证明已掌握运营。硬锤看终盘持有。比率分母为全部配对局，快照待核不算组合命中。各大厅分组表按大厅配对重抽 1,000 次给出逐项 95% 区间。",
           "三条夺冠路径互斥。到五当回合不计入后续轮数。组合且无硬锤的冠军要求到五后至少两轮，仍除以全部配对局。", ""]
    counts, diff, low, high = cumulative_ranks(
        [r[2][0] for r in a.values()], [b[k][2][0] for k in a], [r[0] for r in a.values()])
    out += ["### 名次改善来自哪里", "",
            "每提高一名跨过一条界线。七列净增局数相加再除以配对局数，等于均名改善。"
            "正值表示新模型更常进入相应名次。按大厅聚类，七项一起做 Bonferroni 校正，给出近似 95% 同时区间。"
            "只覆盖本场本次比较，不校正跨模型筛选，不单独决定晋级。", "",
            "|进入前几名|冠军|前二|前三|前四|前五|前六|前七|",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            "|净增局数|" + "|".join(f"{n:+d}" for n in counts) + "|",
            "|变化（百分点）|" + "|".join(f"{100*d:+.2f}" for d in diff) + "|",
            "|区间（百分点）|" + "|".join(f"[{100*l:.2f}, {100*h:.2f}]" for l,h in zip(low, high, strict=True)) + "|", ""]
    labels = ["均名", "冠军", "末二", "T10 前含当回合到五", "T10 前含当回合到五且夺冠",
              "终局四本及以下", "硬锤", "攻略组合命中", "组合命中且到五夺冠", "无硬锤组合命中", "终局待核", *PATH_LABELS]
    if len(next(iter(a.values()))[2]) == len(labels) + len(CORE_LABELS):
        labels.extend(CORE_LABELS)
        out += ["五六本核心要求终盘确实持有攻略主分类的对应核心随从，且达到组合命中标准。"
                "三连、发现等途径也能获得高本牌，不能据此推断购买回合或升本的因果收益。", ""]
    else:
        out += ["未匹配原始卡表，省略五六本核心统计。", ""]
    for group, mech in [("全部", None), ("机械", True), ("无机械", False)]:
        keys = sorted(k for k in a if mech is None or bool(a[k][0] & 16) == mech)
        if not keys:
            continue
        halls, idx = np.unique([a[k][0] for k in keys], return_inverse=True)
        n = len(halls)
        weights = np.random.default_rng(161217).multinomial(n, np.full(n, 1/n), size=1000)
        draws = weights[:, idx.ravel()].astype(np.int32)
        out += [f"### {group} · {len(keys)} 对 · {n} 种大厅", "",
                "|指标|原|新|新减原（均名用名次，其余用百分点）|", "|---|---|---|---|"]
        x, y = [np.asarray([d[k][2] for k in keys], float) for d in (a, b)]
        x[:, 1:] *= 100
        y[:, 1:] *= 100
        low, high = np.percentile((draws @ (y-x)) / draws.sum(axis=1, keepdims=True), [2.5, 97.5], axis=0)
        for label, u, v, l, h in zip(labels, x.mean(0), y.mean(0), low, high, strict=True):
            out.append(f"|{label}|{u:.3f}|{v:.3f}|{v-u:+.3f} [{l:.3f}, {h:.3f}]|")
        out += ["", "|回合|原到达 / 中位|新到达 / 中位|共同到达|原中位|新中位|中位数变化|",
                "|---|---|---|---|---|---|---|"]
        for t in (8, 10, 12, 14):
            pair = [np.array([d[k][1].get(t, np.nan) for k in keys], float) for d in (a, b)]
            cells = [f"{np.isfinite(r).sum()} / {np.nanmedian(r):.1f}" if np.isfinite(r).any() else "0 / —" for r in pair]
            out.append(f"|T{t}|{cells[0]}|{cells[1]}|{power_change(*pair, draws)}|")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("review")
    parser.add_argument("names", nargs="+")
    parser.add_argument("--pool", nargs=3, metavar=("ROOT", "REVIEW", "NAME"))
    args = parser.parse_args()
    if args.pool and len(args.names) != 1:
        parser.error("pool one panel at a time")
    print("\n".join(report(args.root, args.review, p, args.pool) for p in args.names))
