"""Run paired plain/instrumented games. Keep all output in runs/cpu/."""
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from baseline import ROOT, measure, output

PHASES = ("Setup", "Choose", "Apply", "Round", "Combat", "StartTurn", "Other")


def build(folder):
    binary = "cargo.exe" if os.name == "nt" else "cargo"
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo/bin" / binary)
    target = json.loads(output(cargo, "metadata", "--no-deps", "--format-version", "1"))
    suffix = ".exe" if os.name == "nt" else ""
    exe = Path(target["target_directory"]) / f"release/examples/full_games{suffix}"
    modes = {}
    for mode in ("plain", "timed"):
        flags = ["--features", "phase-timing"] if mode == "timed" else []
        subprocess.run([cargo, "build", "--locked", "--release", "-p", "taverngym",
                        "--example", "full_games", *flags], cwd=ROOT, check=True)
        modes[mode] = folder / (mode + suffix)
        shutil.copy2(exe, modes[mode])
    paths = ("Cargo.lock", "Cargo.toml", "crates/taverngym", "benchmarks", "architecture")
    (folder / "source.patch").write_bytes(subprocess.check_output(
        ["git", "diff", "--binary", "HEAD", "--", *paths], cwd=ROOT))
    for path in (Path(__file__), Path(__file__).with_name("baseline.py"),
                 ROOT / "crates/taverngym/src/timing.rs"):
        shutil.copy2(path, folder)
    meta = dict(commit=output("git", "rev-parse", "HEAD"), cpu=platform.processor(),
                platform=platform.platform(), cargo=output(cargo, "--version"),
                changes=output("git", "status", "--short", "--", *paths),
                binaries={k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in modes.items()})
    (folder / "environment.json").write_text(json.dumps(meta, indent=2))
    return modes


def validate(detail, elapsed):
    if set(detail) != set(PHASES) or sum(v["ns"] for v in detail.values()) != elapsed:
        raise ValueError("Exclusive stage timings do not match the entire batch")
    if detail["Setup"]["calls"] != 100 or any(
            detail[k]["calls"] <= 0 for k in PHASES if k != "Other"):
        raise ValueError("Missing or unexpected phase counts")
    apply = detail["Apply"]
    for field in ("calls", "ns"):
        if sum(row[field] for row in apply["actions"].values()) != apply[field]:
            raise ValueError(f"Action {field} do not match Apply")


def action_stats(pairs):
    totals = {}
    for pair in pairs:
        for name, row in pair["phases"]["Apply"]["actions"].items():
            acc = totals.setdefault(name, dict(ns=0, calls=0))
            for field in acc:
                acc[field] += row[field]
    apply_ns = sum(p["phases"]["Apply"]["ns"] for p in pairs)
    total_ns = sum(p["timed"] for p in pairs)
    return {
        name: dict(apply_pct=100 * row["ns"] / apply_ns,
                   game_pct=100 * row["ns"] / total_ns,
                   calls_per_game=row["calls"] / (len(pairs) * 100),
                   us_per_call=row["ns"] / row["calls"] / 1000)
        for name, row in sorted(totals.items(), key=lambda item: -item[1]["ns"])
    }


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = ROOT / "runs/cpu" / f"phases-{stamp}"
    folder.mkdir(parents=True)
    print(folder, flush=True)
    modes = build(folder)
    reference = None
    pairs = []
    for i in range(10):
        pair = {}
        detail = {}
        for mode in (("plain", "timed") if i % 2 == 0 else ("timed", "plain")):
            elapsed, rows = measure(modes[mode], folder, f"{i:02}-{mode}",
                                    phases=detail if mode == "timed" else None)
            if reference is not None and rows != reference:
                raise ValueError(f"Turn or placement mismatch: {i}/{mode}")
            pair[mode] = elapsed
            reference = rows
        validate(detail, pair["timed"])
        pair["phases"] = detail
        pairs.append(pair)

    total = sum(p["timed"] for p in pairs)
    breakdown = {}
    for key in PHASES:
        ns = sum(p["phases"][key]["ns"] for p in pairs)
        calls = sum(p["phases"][key]["calls"] for p in pairs)
        shares = [100 * p["phases"][key]["ns"] / p["timed"] for p in pairs]
        breakdown[key] = dict(percent=100 * ns / total, ms_per_game=ns / len(pairs) / 1e8,
                              range_percent=[min(shares), max(shares)],
                              calls_per_game=calls / len(pairs) / 100 if calls else None)
    report = dict(pairs=len(pairs), games_per_batch=100,
                  results_sha256=hashlib.sha256(reference).hexdigest(),
                  median_ms_per_game={k: statistics.median(p[k] for p in pairs) / 1e8
                                      for k in modes},
                  median_paired_change_pct=statistics.median(
                      100 * (p["timed"] / p["plain"] - 1) for p in pairs),
                  breakdown=breakdown, actions=action_stats(pairs))
    (folder / "pairs.json").write_text(json.dumps(pairs, indent=2))
    (folder / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
