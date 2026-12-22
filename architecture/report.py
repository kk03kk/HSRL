"""Reduce paired runs to anonymized CSV. No weights, hostnames or gameplay logs."""

import csv
import json
import sys
from pathlib import Path
from statistics import median


def write(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        for row in rows:
            writer.writerow([round(x, 5) if isinstance(x, float) else x for x in row])


def total(r):
    return r["observe_ns"] + r["step_ns"]


def speed(r):
    return 1e9 * r["choices"] / total(r)


def pmu(folder, panel, k):
    counters = {}
    for start in range(0, 192, 48):
        events = {}
        for file in folder.glob(f"{panel}-{k}-{start}-*.csv"):
            for row in csv.reader(file.read_text().splitlines()):
                if len(row) < 5 or row[0].startswith("#"):
                    continue
                if float(row[4]) < 99:
                    raise ValueError(f"insufficient event coverage in {file}")
                events[row[2]] = int(row[0])
        assert len(events) == 8
        for key, val in events.items():
            counters[key] = counters.get(key, 0) + val
    return counters


def build(root, out):
    out.mkdir(parents=True, exist_ok=True)
    timings, scaling, events, raw = [], [], [], []
    for panel in range(2):
        check = f"verified-{panel}.json"
        ref = json.loads((root / "win" / check).read_text())
        for name in ("win", "linux", "contrast_win", "contrast", "final_win", "inventory_pair"):
            folder = root / name
            if not folder.exists():
                continue
            test = json.loads((folder / check).read_text())
            if isinstance(test, dict):
                test = [test["checks"], test["actions"], test["choices"]]
            if ref != test:
                raise ValueError(f"mismatch {name} {panel}")
            rows = [json.loads(r) for r in (folder / "samples.jsonl").read_text().splitlines()]
            rows = [r for r in rows if r["panel"] == panel]
            groups = {}
            for row in rows:
                if row.get("n", 16) == 16:
                    groups.setdefault(row["kind"], []).append(row)
                    raw.append(
                        [name, panel]
                        + [
                            row[x]
                            for x in (
                                "kind",
                                "offset",
                                "actions",
                                "choices",
                                "observe_ns",
                                "step_ns",
                            )
                        ]
                    )
            for kind, group in groups.items():
                base = groups["base" if "base" in groups else "before"]
                assert len(group) == 12 and sum(x["choices"] for x in group) == ref[2]
                assert [(x["offset"], x["choices"]) for x in group] == [
                    (x["offset"], x["choices"]) for x in base
                ]
                delta = sorted(100 * (speed(b) / speed(a) - 1) for a, b in zip(base, group))
                timings.append(
                    [
                        name,
                        panel,
                        kind,
                        ref[2],
                        median(map(speed, group)),
                        median(delta),
                        delta[2],
                        delta[9],
                        sum(d > 0 for d in delta),
                        sum(r["observe_ns"] for r in group) / ref[2],
                        sum(r["step_ns"] for r in group) / ref[2],
                    ]
                )
            if name == "linux":
                for k in (1, 2, 4, 8):

                    def level(t, rows=rows):
                        return [r for r in rows if r["n"] == 96 and r["threads"] == t]

                    ratios = [speed(b) / speed(a) for a, b in zip(level(1), level(k), strict=True)]
                    assert len(ratios) == 6
                    scaling.append(
                        [
                            panel,
                            k,
                            median(map(speed, level(k))),
                            median(ratios),
                            median(ratios) / k,
                            min(ratios),
                            max(ratios),
                        ]
                    )
            if name == "contrast":
                for k in (0, 1):
                    c = pmu(folder, panel, k)
                    events.append(
                        [
                            panel,
                            k,
                            ref[2],
                            c["cycles"] / ref[2],
                            c["instructions"] / ref[2],
                            c["instructions"] / c["cycles"],
                            100 * c["branch-misses"] / c["branches"],
                            100 * c["L1-dcache-load-misses"] / c["L1-dcache-loads"],
                            c["L1-dcache-load-misses"] / ref[2],
                            c["cache-misses"] / ref[2],
                            *[c[x] for x in sorted(c)],
                        ]
                    )
    write(
        out / "timings.csv",
        "experiment panel variant decisions median_dps gain_pct lo_pct hi_pct wins obs_ns_per_decision step_ns_per_decision",
        timings,
    )
    write(
        out / "paired.csv",
        "experiment panel variant offset actions decisions observe_ns step_ns",
        raw,
    )
    write(out / "scaling.csv", "panel threads median_dps speedup efficiency min max", scaling)
    write(
        out / "counters.csv",
        "panel optimized decisions cycles_pd insns_pd ipc branch_miss_pct l1_load_miss_pct l1_misses_pd cache_misses_pd L1_miss L1_load branch_miss branches cache_miss cache_ref cycles instructions",
        events,
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
