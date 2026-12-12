#!/usr/bin/env python3
"""Read-only health watcher for the 37.2.2 / LV1 ten-race 3x3h campaign.

Run on the NUS login node. Prints a compact report plus an ALERT block.
Exit code: 0 = report produced (even with alerts), 2 = campaign dir missing.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

CAMP = Path(os.environ.get(
    "CAMP", str(Path.home() / "projects/HSRL/artifacts/audits/37.2.2-lv1-ten-cont")))
JOBS = {
    "seg1": os.environ.get("JOB_S1", "1301287"),
    "seg2": os.environ.get("JOB_S2", "1301288"),
    "seg3": os.environ.get("JOB_S3", "1301289"),
}
STALE_SECONDS = int(os.environ.get("STALE_SECONDS", "1200"))
PENDING_WARN_SECONDS = int(os.environ.get("PENDING_WARN_SECONDS", "7200"))
KL_WARN = float(os.environ.get("KL_WARN", "0.02"))
TERMINAL_OK = {"COMPLETED"}
TERMINAL_BAD = {"FAILED", "CANCELLED", "CANCELLED+", "TIMEOUT", "NODE_FAIL",
                "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL", "DEADLINE"}


def sh(cmd: list[str]) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        return p.returncode, (p.stdout + p.stderr).strip()
    except Exception as exc:  # noqa: BLE001 - report, never raise
        return 99, f"{type(exc).__name__}: {exc}"


def read_json(path: Path):
    try:
        return json.loads(path.read_bytes())
    except Exception:  # noqa: BLE001 - partially written files are expected
        return None


def hms(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def parse_ts(text: str) -> float | None:
    text = (text or "").strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).timestamp()
        except ValueError:
            continue
    return None


def main() -> int:
    if not CAMP.is_dir():
        print(f"FATAL campaign dir missing: {CAMP}")
        return 2

    now = time.time()
    print(f"NOW {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")
    print(f"CAMPAIGN {CAMP}")

    ids = ",".join(JOBS.values())
    rc_q, squeue = sh(["squeue", "-h", "-j", ids, "-o", "%i|%j|%T|%M|%V|%R"])
    print(f"--- squeue (rc={rc_q}) ---")
    print(squeue if squeue else "(empty: no job in queue)")
    rc_a, sacct = sh(["sacct", "-X", "-P", "-j", ids,
                      "-o", "JobID,JobName,State,ExitCode,Elapsed,Start,End"])
    print(f"--- sacct (rc={rc_a}) ---")
    print(sacct if sacct else "(empty)")
    rc_s, start = sh(["squeue", "--start", "-j", ids])
    if rc_s == 0 and start:
        print("--- squeue --start ---")
        print(start)

    live = {}
    for line in squeue.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 6:
            continue
        job, _name, state, elapsed, submitted, where = parts[:6]
        live[job] = {"state": state, "elapsed": elapsed,
                     "submitted": submitted, "where": where}
    done = {}
    for line in sacct.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 7 or not parts[0].isdigit():
            continue
        job, _name, state, exit_code, elapsed, begin, end = parts[:7]
        done[job] = {"state": state, "exit": exit_code,
                     "elapsed": elapsed, "start": begin, "end": end}

    alerts: list[str] = []
    wall_total = 0.0
    print("--- segments ---")
    for name, job in JOBS.items():
        seg = CAMP / name
        info = live.get(job, {})
        fin = done.get(job, {})
        state = info.get("state") or fin.get("state") or "-"
        elapsed = info.get("elapsed") or fin.get("elapsed") or ""
        where = info.get("where") or fin.get("end") or ""
        print(f"SEG {name} job={job} state={state} elapsed={elapsed} where={where}")

        cont = read_json(seg / "continuation.json")
        rel = read_json(seg / "release.json")
        end = read_json(seg / "endpoint.json")
        iters = sorted(glob.glob(str(seg / "training" / "iteration-*.json")))
        latest_pt = seg / "training" / "latest.pt"

        if rel is not None:
            print(f"    bound parent_iter={rel.get('iteration')} seed={rel.get('next_game_seed')}")
        if cont is not None:
            print(f"    continuation iter={cont.get('iteration')} seed={cont.get('next_game_seed')}")
        if iters:
            first = read_json(Path(iters[0])) or {}
            last_p = Path(iters[-1])
            last = read_json(last_p) or {}
            opt = last.get("optimization") or {}
            age = now - last_p.stat().st_mtime
            kl = opt.get("after", {}).get("kl")
            stops: Counter = Counter()
            max_kl = 0.0
            repl_turn = repl_combat = 0
            for p in iters:
                row = read_json(Path(p)) or {}
                o = row.get("optimization") or {}
                s = row.get("sampling") or {}
                stops[o.get("stop", "?")] += 1
                k = o.get("after", {}).get("kl")
                if isinstance(k, (int, float)):
                    max_kl = max(max_kl, float(k))
                repl_turn += len(s.get("turn_limit_replacements") or [])
                repl_combat += len(s.get("combat_cutoff_replacements") or [])
            kl_txt = f"{kl:.5f}" if isinstance(kl, (int, float)) else str(kl)
            print(f"    iters={len(iters)} {first.get('iteration')}..{last.get('iteration')}"
                  f" newest_age={hms(age)} last_kl={kl_txt} max_kl={max_kl:.5f}")
            print(f"    stops={dict(stops)} turn_limit={repl_turn} combat_cutoff={repl_combat}")
            pt_age = now - latest_pt.stat().st_mtime if latest_pt.exists() else None
            print(f"    latest.pt={'yes' if latest_pt.exists() else 'no'}"
                  + (f" age={hms(pt_age)} size={latest_pt.stat().st_size >> 20}MiB"
                     if pt_age is not None else ""))
            if state == "RUNNING" and age > STALE_SECONDS:
                alerts.append(f"{name}: RUNNING but newest iteration {hms(age)} old")
            if max_kl > KL_WARN:
                alerts.append(f"{name}: max_final_kl {max_kl:.5f} > warn {KL_WARN}")
            bad = [k for k in stops if k != "all_minibatches"]
            if bad:
                alerts.append(f"{name}: non-clean minibatch stops {bad}")
        elif state == "RUNNING":
            alerts.append(f"{name}: RUNNING with no iteration json yet")
        if end is not None:
            print(f"    ENDPOINT iter={end.get('iteration')} from={end.get('from_iteration')}"
                  f" seed={end.get('next_game_seed')}"
                  f" elapsed={end.get('elapsed_seconds')}")
            if isinstance(end.get("elapsed_seconds"), (int, float)):
                wall_total += float(end["elapsed_seconds"])
            if (cont is not None and isinstance(end.get("iteration"), int)
                    and isinstance(cont.get("iteration"), int)
                    and end["iteration"] <= cont["iteration"]):
                alerts.append(f"{name}: endpoint iteration does not advance")
        else:
            print("    ENDPOINT none")
        if state in ("PENDING", "CONFIGURING", "REQUEUED"):
            waiting_on_dependency = "Dependency" in str(where)
            sub = parse_ts(info.get("submitted", ""))
            if (not waiting_on_dependency and sub is not None
                    and now - sub > PENDING_WARN_SECONDS):
                alerts.append(f"{name}: pending {hms(now - sub)} (> {hms(PENDING_WARN_SECONDS)})")
        if state in TERMINAL_BAD:
            alerts.append(f"{name}: job state {state} exit={fin.get('exit', '?')}")
            log = CAMP / "logs" / f"{name}-{job}.out"
            if log.exists():
                tail = log.read_text(errors="replace").splitlines()[-12:]
                print(f"    LOGTAIL {log.name}:")
                for line in tail:
                    print(f"      {line[:300]}")

    print(f"--- TOTAL trained wall (sum of endpoints) {hms(wall_total)} ---")
    print("--- ALERTS ---")
    if alerts:
        for a in alerts:
            print("ALERT " + a)
    else:
        print("ALERT none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
