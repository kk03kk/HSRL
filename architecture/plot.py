"""Rebuild the paper figure from the published tables."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / "results"
colors = ["#087E83", "#BE572D"]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": "#162D42",
        "axes.labelcolor": "#435769",
        "xtick.color": "#435769",
        "ytick.color": "#435769",
        "svg.hashsalt": "hsrl",
        "svg.fonttype": "none",
    }
)


def rows(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


fig, axs = plt.subplots(2, 2, figsize=(11.6, 7.8))
fig.subplots_adjust(top=0.8, bottom=0.13, left=0.09, right=0.95, wspace=0.32, hspace=0.56)
fig.text(0.09, 0.931, "CPU cost of replaying frozen policy decisions", weight="bold", size=21)
fig.text(
    0.09,
    0.886,
    "HSRL    /    Xeon E5-2620 v3    /    384 games across two opponent settings",
    size=11,
)
for a, name, unit in zip(
    axs.flat,
    [
        "Timewarp index  ·  throughput gain",
        "Worker scaling  ·  96 games per batch",
        "Cache capacity  ·  8-way LRU, 64 B lines",
        "Branch prediction  ·  4,096 counters",
    ],
    ["Paired median (%)", "Speedup vs. 1 worker", "Miss rate (%)", "Misprediction rate (%)"],
):
    a.set_title(name, loc="left", fontweight="bold", pad=12)
    a.set_ylabel(unit)
    a.grid(axis="y", color="#DDE6EA")
    a.set_axisbelow(True)
    a.spines[["top", "right", "left"]].set_visible(False)
    a.spines["bottom"].set_color("#A5B5C1")
    a.tick_params(length=0, pad=6)

for i, label in enumerate(["Original", "Mixed"]):
    color = colors[i]
    a, b, c, d = axs.flat
    t = next(
        x
        for x in rows("timings")
        if x["experiment"] == "contrast" and x["variant"] == "after" and x["panel"] == str(i)
    )
    v = float(t["gain_pct"])
    a.bar(
        i,
        v,
        color=color,
        width=0.5,
        yerr=[[v - float(t["lo_pct"])], [float(t["hi_pct"]) - v]],
        capsize=6,
    )
    a.text(i, float(t["hi_pct"]) + 1, f"+{v:.1f}%", ha="center", weight="bold")
    a.set_xticks([0, 1], ["Original", "Mixed"])
    a.set_ylim(0, 32)
    scale = [float(x["speedup"]) for x in rows("scaling") if x["panel"] == str(i)]
    b.plot(range(4), scale, "o-", lw=2, color=color, label=label)
    b.set_xticks(range(4), ["1", "2", "4", "8 (SMT)"])
    b.set_ylim(0.95, 1.45)
    trace = rows(f"model{i + 1}")

    def rate(r):
        return 100 * int(r["misses"]) / int(r["events"])

    c.plot(range(6), [rate(x) for x in trace[:6]], "o-", color=color, lw=2)
    c.set_xticks(range(6), ["8", "16", "32", "64", "128", "256 KiB"])
    c.set_ylim(0, 6)
    d.bar(
        [j + (i - 0.5) * 0.36 for j in range(4)],
        [rate(x) for x in trace if x["entries"] == "4096"],
        color=color,
        width=0.34,
    )
    d.set_xticks(range(4), ["Bimodal", "Gshare 4", "Gshare 8", "Gshare 12"])
b.legend(frameon=False, loc="lower right")
fig.text(
    0.09,
    0.035,
    "Top: measured replay. Error bars span the 3rd to 10th of 12 paired changes.    Bottom: 3M instructions per simulated window.",
    size=9,
)
fig.savefig(ROOT / "overview.svg", metadata={"Date": None})
fig.savefig(ROOT / "overview.png", dpi=135)
svg = ROOT / "overview.svg"
svg.write_text(
    "\n".join(line.rstrip() for line in svg.read_text(encoding="utf8").splitlines()) + "\n",
    encoding="utf8",
)
