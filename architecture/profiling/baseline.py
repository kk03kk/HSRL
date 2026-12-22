"""Validate the single-thread game workload before measuring throughput."""
import csv
import hashlib
import io
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def measure(exe, folder, name, control=False, *, phases=None, holdout=False):
    if control and holdout:
        raise ValueError("control and holdout cannot be combined")
    first = 1000 if holdout else 0
    cmd = [exe]
    if control or holdout:
        cmd.append("--cap-one" if control else "--holdout")
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=False)
    (folder / f"{name}.csv").write_bytes(result.stdout)
    (folder / f"{name}.log").write_bytes(result.stderr)
    rows = list(csv.DictReader(io.StringIO(result.stdout.decode())))
    expected = "turn_limit" if control else "ok"
    if (result.returncode != int(control)
            or [int(r["seed"]) for r in rows] != list(range(first, first + 100))
            or any(r["status"] != expected for r in rows)):
        raise RuntimeError(f"Invalid workload: see {folder / name}")
    log = result.stderr.strip()
    if phases is not None:
        detail, log = log.split(b"\n", 1)
        phases.update(json.loads(detail))
    match = re.fullmatch(rb"valid=(\d+)/100 elapsed_ns=(\d+)", log)
    if not match or int(match[1]) != (0 if control else 100):
        raise RuntimeError(f"Unexpected benchmark summary: {result.stderr!r}")
    return int(match[2]), result.stdout


def main():
    binary = "cargo.exe" if os.name == "nt" else "cargo"
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo/bin" / binary)
    subprocess.run([cargo, "build", "--release", "--locked", "-p",
                    "taverngym", "--example", "full_games"], cwd=ROOT, check=True)
    target = json.loads(output(cargo, "metadata", "--no-deps", "--format-version", "1"))
    exe = Path(target["target_directory"]) / "release/examples/full_games"
    if os.name == "nt":
        exe = exe.with_suffix(".exe")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = ROOT / "runs/cpu" / stamp
    folder.mkdir(parents=True)
    print(folder, flush=True)
    for path in ("benchmarks/full_games.rs", "crates/taverngym/Cargo.toml",
                 "architecture/profiling/baseline.py", "Cargo.lock", "rust-toolchain.toml"):
        shutil.copyfile(ROOT / path, folder / Path(path).name)
    tracked = ("Cargo.toml", "Cargo.lock", "crates/taverngym", "benchmarks", "architecture")
    (folder / "source.patch").write_bytes(subprocess.check_output(
        ["git", "diff", "--binary", "HEAD", "--", *tracked], cwd=ROOT))
    meta = dict(commit=output("git", "rev-parse", "HEAD"),
                changes=output("git", "status", "--short", "--", *tracked),
                platform=platform.platform(), cpu=platform.processor(),
                cargo=output(cargo, "--version"), binary=hashlib.sha256(exe.read_bytes()).hexdigest())
    (folder / "environment.json").write_text(json.dumps(meta, indent=2))
    measure(exe, folder, "control", control=True)
    times = []
    reference = None
    for index in range(5):
        elapsed, results = measure(exe, folder, f"run-{index}")
        if reference is not None and results != reference:
            raise RuntimeError(f"Per-seed results changed in run {index}")
        reference = results
        times.append(elapsed)
    seconds = statistics.median(times) / 1_000_000_000
    report = dict(elapsed_ns=times, median_ms_per_game=seconds * 1000 / 100,
                  games_per_second=100 / seconds, control_rejected=100,
                  results_sha256=hashlib.sha256(reference).hexdigest())
    summary = json.dumps(report, indent=2)
    (folder / "summary.json").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
