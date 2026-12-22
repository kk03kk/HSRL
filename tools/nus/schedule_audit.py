"""Read-only Direct V2 scheduling audit. Times are NUS local (UTC+8)."""
import argparse
import collections
import datetime as dt
import io
import json
import os
import shlex
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TZ = dt.timezone(dt.timedelta(hours=8))


def stamp(value):
    if value in ("Unknown", "None", "N/A", ""):
        return None
    return dt.datetime.fromisoformat(value).replace(tzinfo=TZ)


def timeline(lines, start, end, registry):
    """Partition wall time only once, including smoke failures absent from registry."""
    kinds = {str(v["job"]): v["key"] for v in registry.values()}
    periods = []
    jobs = []
    for line in lines:
        job, name, submit, eligible, began, finished, state, partition = line.split("|")
        if not partition.startswith("gpu") or not name.startswith("D2"):
            continue
        submit, eligible, began, finished = map(stamp, (submit, eligible, began, finished))
        if state == "PENDING":
            began = finished = None
        if submit is None or submit >= end or (finished and finished <= start):
            continue
        if not finished and state not in ("PENDING", "RUNNING", "COMPLETING"):
            raise ValueError(f"Missing end time for {job}")
        finish = min(finished or end, end)
        limit = min(began or finish, finish)
        admit = min(eligible or limit, limit)
        role = kinds.get(job, "smoke" if name.lower().startswith("d2smoke") else "other")
        if role == "train" and state not in ("COMPLETED", "RUNNING", "COMPLETING"):
            role = "other"
        periods += [(submit, admit, "not_eligible"), (admit, limit, "queue"), (limit, finish, role)]
        jobs.append((job, name, state))
    edges = sorted({start, end} | {v for a, b, _ in periods for v in (a, b) if start < v < end})
    order = ("train", "smoke", "other", "queue", "not_eligible")
    totals = collections.Counter()
    gaps = []
    for a, b in zip(edges, edges[1:]):
        active = {label for left, right, label in periods if left <= a < right}
        label = next((k for k in order if k in active), "no_job")
        totals[label] += int((b-a).total_seconds())
        if label == "no_job":
            gaps.append([a.isoformat(), b.isoformat()])
    return dict(seconds=totals, no_job_intervals=gaps, jobs=jobs)


def recipe_fields(recipe, release, job):
    """Compare optimization settings while ignoring parent identity and resume position."""
    fields = {k: v for k, v in recipe.items() if k not in {
        "parent_iteration", "parent_sha256", "next_game_seed", "previous_train_bank_sha256",
        "saving_reserve_seconds", "slurm_window_seconds", "train_arena_plan",
    }}
    training = release["training"]
    for key in ("lobby_course", "train_pool_fraction", "policy_mode", "stop_at_focal_placement"):
        fields[key] = training[key]
    fields["kl_anchor"] = {k: v for k, v in training["kl_anchor"].items()
                           if k not in ("policy", "policy_sha256")}
    fields["entropy_objective"] = recipe.get("entropy_objective", job.get("entropy_objective", "action"))
    fields["curriculum"] = training.get("curriculum")
    return fields


def scheduled_jobs(cfg):
    """Include independent learning runs without treating CPU diagnostics as training."""
    jobs = dict(cfg["jobs"])
    for name, row in cfg.get("school17", {}).get("jobs", {}).items():
        if row.get("key") not in ("train", "smoke"):
            continue
        if name in jobs or any(str(x["job"]) == str(row["job"]) for x in jobs.values()):
            raise ValueError(f"Duplicate scheduled job {name}")
        jobs[name] = row
    return jobs


def query(cmd, binary=False):
    return subprocess.check_output(["ssh", "-o", "BatchMode=yes", os.environ.get("HSRL_NUS_HOST") or (ROOT / "runs/nus-tunnel/host.txt").read_text().strip(), cmd],
                                   text=not binary, timeout=45)


def compare(cfg, names):
    jobs = scheduled_jobs(cfg)
    for name in names:
        if jobs.get(name, {}).get("key") not in ("train", "smoke"):
            raise ValueError(name)
    paths = [f"{name}/{file}.json" for name in names for file in ("recipe", "release")]
    data = query("cd ~/projects/HSRL/" + shlex.quote(cfg["root"]) + " && tar cf - " +
                 shlex.join(paths), binary=True)
    fields = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for name in names:
            recipe, release = [json.load(tar.extractfile(f"{name}/{k}.json")) for k in ("recipe", "release")]
            fields[name] = recipe_fields(recipe, release, jobs[name])
    keys = sorted(set().union(*fields.values()))
    return {k: {n: f.get(k) for n, f in fields.items()} for k in keys
            if any(k not in f or f[k] != fields[names[0]].get(k) for f in fields.values())}


def successor_paths(gpu, jobs):
    """List queued GPU work leading from each running trainer to the next trainer."""
    registered = {str(v["job"]): (name, v) for name, v in jobs.items()}
    blocked = {"JobHeldUser", "JobHeldAdmin", "DependencyNeverSatisfied"}
    pending = {n: dep for n, _, state, dep, reason, _ in gpu
               if n in registered and state == "PENDING" and reason.strip("()") not in blocked}
    paths = {}
    for job, _, state, *_ in gpu:
        if state != "RUNNING" or job not in registered or registered[job][1]["key"] != "train":
            continue
        paths[job] = []
        for n, dep in pending.items():
            if f"afterok:{job}(" not in dep:
                continue
            name, spec = registered[n]
            if spec["key"] == "train":
                paths[job].append([n])
            elif spec["key"] == "smoke":
                for target, dependency in pending.items():
                    child = registered[target][1]
                    if (child["key"] == "train" and child.get("verified_smoke") == name
                            and f"afterok:{n}(" in dependency):
                        paths[job].append([n, target])
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", help="Local ISO time. Defaults to now.")
    parser.add_argument("--start", help="Defaults to 12 hours before end.")
    parser.add_argument("--compare", nargs="+", help="Registered, started training directories")
    args = parser.parse_args()
    cfg = json.loads((ROOT / "deploy/37.2.2-direct-v1.json").read_bytes())["direct_v2"]
    now = dt.datetime.now(TZ).replace(microsecond=0)
    end = stamp(args.end) if args.end else now
    start = stamp(args.start) if args.start else end - dt.timedelta(hours=12)
    if not start < end <= now:
        parser.error("Require a past, nonempty window")
    fmt = "%Y-%m-%dT%H:%M:%S"
    lines = query(f"sacct -nPX -S {start:{fmt}} -E {end:{fmt}} "
                  "--format=JobID,JobName,Submit,Eligible,Start,End,State,Partition").splitlines()
    jobs = scheduled_jobs(cfg)
    report = timeline(lines, start, end, jobs)
    report.update(start=start.isoformat(), end=end.isoformat())
    queue = query("squeue --me -h -o '%i|%j|%T|%E|%R|%P'").splitlines()
    gpu = [line.split("|") for line in queue if line.split("|")[-1].startswith("gpu")
           and line.split("|")[1].startswith("D2")]
    report["live_gpu"] = gpu
    paths = successor_paths(gpu, jobs)
    report["successor_paths"] = paths
    report["successor_check"] = {job: [path[-1] for path in targets]
                                 for job, targets in paths.items()}
    if args.compare:
        report["compared"] = args.compare
        report["recipe_changes"] = compare(cfg, args.compare)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
