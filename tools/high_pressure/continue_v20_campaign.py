"""Score a frozen V2.0 segment and queue its next compatible continuation."""

import argparse
from collections import defaultdict
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    pending.replace(path)


def score_pair(work, parent):
    sys.path.insert(0, str(work))
    from score_v13 import describe, load_shard, paired_interval

    report = read(work / "results.json")
    old = read(parent / "endpoint.json")
    new = read(work / "endpoint.json")
    expected = deepcopy(old["config"])
    if (work / "economy-boundary.json").is_file():
        expected["branch"]["economy_boundary_width"] = read(work / "economy-boundary.json")["width"]
    assert new["from_iteration"] == old["iteration"] and new["config"] == expected
    assert (report["candidate_policy"], report["iteration"]) == (new["policy_sha256"], new["iteration"])
    release = read(work / "project/deploy/37.2-v2.0.json")
    settings = release["evaluation"]
    reward = settings["placement_reward_tenths"]
    groups = defaultdict(list)
    before, after = [], []
    for i in range(settings["games"] // settings["shard_size"]):
        def shard(folder, endpoint):
            data = load_shard(folder / "evaluation" / f"shard-{i}.json.gz")
            assert data["identity"] == dict(engine=release["arena"]["engine"],
                wheel_sha256=release["arena"]["wheel_sha256"], iteration=endpoint["iteration"],
                seed_manifest=settings["seed_manifest_sha256"], policy=endpoint["policy_sha256"],
                bank=release["arena"]["holdout_bank_sha256"], ghost_policy=release["arena"]["ghost_policy"])
            assert len(data["rows"]) == settings["shard_size"]
            return data["rows"]

        for left, right in zip(shard(parent, old), shard(work, new), strict=True):
            assert all(left[k] == right[k] for k in ("seed", "seat", "lobby"))
            a, b = left["rank"], right["rank"]
            assert 1 <= a <= 8 and 1 <= b <= 8
            before.append(a)
            after.append(b)
            groups[left["lobby"]].append(reward[b - 1] - reward[a - 1])
    assert len(after) == settings["games"]
    assert len(groups) == settings["lobbies"]
    baseline, candidate = describe(before, reward), describe(after, reward)
    assert candidate == report["candidate"]
    bootstrap = settings["paired_bootstrap"]
    return dict(parent=old["iteration"], iteration=new["iteration"], parent_metrics=baseline,
                candidate_metrics=candidate, delta=(sum(map(sum, groups.values())) / (10 * len(after))),
                paired_95pct_ci=paired_interval(groups, bootstrap["resamples"], bootstrap["seed"]),
                panel="reused-development-monitor")


def install_boundary_profile(target, configuration):
    profile = target.parent / "economy-boundary-profile"
    evidence = profile / "verified.json"
    if not evidence.is_file():
        return
    subprocess.run(["sha256sum", "--quiet", "--check", "inputs.sha256"], cwd=profile, check=True)
    proof = read(evidence)
    assert proof["width"] == 2.0 and proof["passed"]
    for name in ("train_v13.py", "verify_curve_training.py", "evaluate_v13.py", "v13_performance.py",
                 "anchored_checkpoint.py", "unified_economy.py", "smooth_economy_boundary.py"):
        shutil.copyfile(profile / name, target / name)
    write(target / "economy-boundary.json", dict(width=proof["width"], research_receipt_sha256=sha(evidence)))
    configuration["branch"]["economy_boundary_width"] = proof["width"]
    manifest = target / "inputs.sha256"
    names = {line.split(maxsplit=1)[1] for line in manifest.read_text().splitlines()}
    names.update(("anchored_checkpoint.py", "unified_economy.py", "smooth_economy_boundary.py",
                  "economy-boundary.json"))
    manifest.write_text("".join(f"{sha(target / name)}  {name}\n" for name in sorted(names)))


def prepare(source, target, *, allow_boundary=True):
    subprocess.run(["sha256sum", "--quiet", "--check", "inputs.sha256"], cwd=source, check=True)
    endpoint = read(source / "endpoint.json")
    assert sha(source / "training/latest.pt") == endpoint["checkpoint_sha256"]
    assert sha(source / "final-policy.pt") == endpoint["policy_sha256"]
    target.mkdir(exist_ok=False)
    source_files = [line.split(maxsplit=1)[1] for line in (source / "inputs.sha256").read_text().splitlines()]
    files = set(source_files) - {"resume-entry.json", "parent.json"}
    for name in sorted(files):
        src, dst = source / name, target / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    write(target / "parent.json", dict(path=str(source), iteration=endpoint["iteration"],
          endpoint_sha256=sha(source / "endpoint.json"), checkpoint_sha256=endpoint["checkpoint_sha256"],
          policy_sha256=endpoint["policy_sha256"]))
    files.add("parent.json")
    (target / "inputs.sha256").write_text("".join(f"{sha(target / name)}  {name}\n" for name in sorted(files)))
    (target / "project/artifacts").symlink_to((source / "project/artifacts").resolve(), target_is_directory=True)
    (target / "training").mkdir()
    shutil.copyfile(source / "training/latest.pt", target / "training/latest.pt")
    assert sha(target / "training/latest.pt") == endpoint["checkpoint_sha256"]
    configuration = deepcopy(endpoint["config"])
    if source.name == "stage-01" and allow_boundary:
        install_boundary_profile(target, configuration)
    write(target / "resume-entry.json", dict(iteration=endpoint["iteration"],
          parent_sha256=endpoint["checkpoint_sha256"], checkpoint_sha256=endpoint["checkpoint_sha256"],
          configuration=configuration, source_endpoint=str(source / "endpoint.json")))


def submit(work, key, options, script):
    receipt = work / f"{key}.job"
    if receipt.is_file():
        job_id = receipt.read_text().strip().split(";")[0]
    else:
        output = str(work / (key + ("-%A-%a.log" if key == "evaluate" else "-%j.log")))
        job_id = subprocess.check_output(["sbatch", "--parsable", "-o", output, "-J", f"hsrl-v20-{key}",
                                         *options, *map(str, script)], cwd=work, text=True).strip().split(";")[0]
        assert job_id.isdigit()
        receipt.write_text(job_id + "\n")
    assert job_id.isdigit()
    return job_id


def arm(work, parent, limit):
    train = submit(work, "train", ["-p", "gpu", "--gres=gpu:h100-96:1", "-c", "8", "--mem=48G",
                                  "-t", "03:00:00"], [work / "v20_segment.sh", "train", work])
    evaluate = submit(work, "evaluate", ["-p", "gpu", "--gres=gpu:h100-47:1", "-c", "8", "--mem=36G",
          "-t", "00:12:00", "--array=0-3%1", f"--dependency=afterok:{train}", "--kill-on-invalid-dep=yes"],
          [work / "v20_segment.sh", "evaluate", work])
    score = submit(work, "score", ["-p", "normal", "-c", "2", "--mem=8G", "-t", "00:10:00",
          f"--dependency=afterok:{evaluate}", "--kill-on-invalid-dep=yes"], [work / "v20_segment.sh", "score", work])
    callback = submit_callback(work, parent, limit, score)
    return dict(train=int(train), evaluate=int(evaluate), score=int(score), callback=int(callback),
                parent=read(parent / "endpoint.json")["iteration"])


def submit_callback(work, parent, limit, score):
    return submit(work, "advance", ["-p", "normal", "-c", "1", "--mem=4G", "-t", "00:10:00",
          f"--dependency=afterok:{score}", "--kill-on-invalid-dep=yes"],
          [work.parent / "advance.sh", Path(__file__).resolve(), work, parent, limit])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("parent", type=Path)
    cli.add_argument("limit", type=int)
    cli.add_argument("--arm-existing", action="store_true")
    args = cli.parse_args()
    work, parent = args.work.resolve(), args.parent.resolve()
    with (work.parent / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.arm_existing:
            job = submit_callback(work, parent, args.limit, (work / "score.job").read_text().strip())
            print(job, flush=True)
            return
        pair = score_pair(work, parent)
        write(work / "paired-parent.json", pair)
        index = int(work.name.removeprefix("stage-"))
        decision = dict(pair=pair, matched_resource="h100-96")
        if (work.parent / "pause").exists():
            decision["outcome"] = "paused"
        elif pair["paired_95pct_ci"][1] < 0:
            decision["outcome"] = "confirmed-regression"
            if index < args.limit and (work / "economy-boundary.json").is_file() and not (
                    parent / "economy-boundary.json").is_file():
                target = work.with_name(f"stage-{index + 1:02d}")
                if not target.exists():
                    prepare(parent, target, allow_boundary=False)
                assert read(target / "resume-entry.json")["source_endpoint"] == str(parent / "endpoint.json")
                launched = arm(target, parent, args.limit)
                write(target / "launch.json", launched)
                decision.update(outcome="rollback-to-parent", next=launched)
        elif index >= args.limit:
            decision["outcome"] = "planned-window-completed"
            original = Path(read(work.parent / "stage-01/resume-entry.json")["source_endpoint"]).parent
            subprocess.run([sys.executable, str(work.parent / "verify_v20_confirmation.py"),
                            "launch", str(work.parent), str(original)], check=True)
            decision["confirmation"] = read(work.parent / "confirmation/launch.json")
        else:
            target = work.with_name(f"stage-{index + 1:02d}")
            if not target.exists():
                prepare(work, target)
            assert read(target / "resume-entry.json")["source_endpoint"] == str(work / "endpoint.json")
            launched = arm(target, work, args.limit)
            write(target / "launch.json", launched)
            decision.update(outcome="continue", next=launched)
        write(work / "continuation-decision.json", decision)
        print(json.dumps(decision), flush=True)


if __name__ == "__main__":
    main()
