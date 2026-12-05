"""Lock and score a single promoted candidate on a fresh V1.4 seed panel."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import sys

from continue_v20_campaign import read, sha, write, submit


def launch(campaign, original):
    folder = campaign / "confirmation"
    seeds = read(folder / "seeds.json")
    assert len(seeds) == len({row["seed"] for row in seeds}) == 2016
    assert len({(row["lobby"], row["seat"]) for row in seeds}) == 2016
    assert not {row["seed"] for row in seeds} & {row["seed"] for row in read(original / "eval-seeds.json")}
    choices = [original, *(path for path in sorted(campaign.glob("stage-*")) if (path / "results.json").is_file())]
    selected = max(choices, key=lambda path: (read(path / "results.json")["candidate"]["hsrl_score"],
                                               -read(path / "endpoint.json")["iteration"]))
    endpoint = read(selected / "endpoint.json")
    policy = selected / "final-policy.pt"
    assert sha(policy) == endpoint["policy_sha256"]
    project = folder / "project"
    release = read(original / "project/deploy/37.2-v2.0.json")
    incumbent = original / "project" / release["policy"]["path"]
    assert sha(incumbent) == release["policy"]["sha256"]
    lock = dict(selected=str(selected), baseline=str(incumbent.resolve()), candidate=str(policy),
                baseline_sha256=sha(incumbent), candidate_sha256=sha(policy), baseline_iteration=release["iteration"],
                candidate_iteration=endpoint["iteration"], seeds_sha256=sha(folder / "seeds.json"),
                seed_count=len(seeds), selection_panel="reused-development-monitor")
    sealed = folder / "lock.json"
    if sealed.exists():
        assert read(sealed) == lock
    else:
        (project / "deploy").mkdir(parents=True, exist_ok=True)
        (project / "artifacts").symlink_to((original / "project/artifacts").resolve(), target_is_directory=True)
        code = ["evaluate_v13.py", "evaluate_global_curve.py", "score_v13.py"]
        if (selected / "economy-boundary.json").is_file():
            code.extend(("anchored_checkpoint.py", "unified_economy.py", "smooth_economy_boundary.py"))
        for name in code:
            shutil.copyfile(selected / name, folder / name)
        release["evaluation"].update(games=len(seeds), lobbies=252, shard_size=252,
                                     seed_manifest=str(folder/"seeds.json"), seed_manifest_sha256=lock["seeds_sha256"])
        write(project / "deploy/37.2-v2.0.json", release)
        runtime = (project / release["arena"]["runtime"]).resolve()
        runner = folder / "confirm.sh"
        runner.write_text(f'''#!/bin/bash
#SBATCH --exclude=xgpi0,xgpi11
set -euo pipefail
cd "{folder}"
sha256sum --quiet --check inputs.sha256
case "$1" in
baseline) candidate="{lock['baseline']}"; digest="{lock['baseline_sha256']}" ;;
candidate) candidate="{lock['candidate']}"; digest="{lock['candidate_sha256']}" ;;
*) exit 2 ;;
esac
exec bash "{runtime}/run.sh" "{runtime}" "{folder}/evaluate_v13.py" "{project}" "{folder}/$1" \
 "$SLURM_ARRAY_TASK_ID" --release deploy/37.2-v2.0.json --policy "$candidate" --policy-sha256 "$digest" --capture-champions
''')
        files = ("confirm.sh", *code, "project/deploy/37.2-v2.0.json", "seeds.json")
        (folder / "inputs.sha256").write_text("".join(f"{sha(folder/name)}  {name}\n" for name in files))
        write(sealed, lock)
    options = ["-p", "gpu", "--gres=gpu:h100-47:1", "-c", "8", "--mem=36G", "-t", "00:12:00", "--array=0-7%1"]
    baseline = submit(folder, "confirm-baseline", options, [folder / "confirm.sh", "baseline"])
    candidate = submit(folder, "confirm-candidate", [*options, f"--dependency=afterok:{baseline}",
                         "--kill-on-invalid-dep=yes"], [folder / "confirm.sh", "candidate"])
    job = submit(folder, "confirm-score", ["-p", "normal", "-c", "2", "--mem=8G", "-t", "00:10:00",
                         f"--dependency=afterok:{candidate}", "--kill-on-invalid-dep=yes"],
                         [campaign / "advance.sh", Path(__file__).resolve(), "score", campaign, original])
    write(folder / "launch.json", dict(baseline=int(baseline), candidate=int(candidate), score=int(job), **lock))


def score(folder):
    sys.path.insert(0, str(folder))
    from score_v13 import describe, load_panel, paired_interval

    subprocess.run(["sha256sum", "--quiet", "--check", "inputs.sha256"], cwd=folder, check=True)
    release = read(folder / "project/deploy/37.2-v2.0.json")
    lock = read(folder / "lock.json")
    seed_file = folder / "seeds.json"
    assert sha(seed_file) == lock["seeds_sha256"] == release["evaluation"]["seed_manifest_sha256"]
    seeds = read(seed_file)
    settings = release["evaluation"]
    before, before_identity = load_panel(folder / "baseline", seeds, release, baseline=False)
    after, after_identity = load_panel(folder / "candidate", seeds, release, baseline=False)
    assert (before_identity["policy"], before_identity["iteration"]) == (lock["baseline_sha256"], lock["baseline_iteration"])
    assert (after_identity["policy"], after_identity["iteration"]) == (lock["candidate_sha256"], lock["candidate_iteration"])
    reward = settings["placement_reward_tenths"]
    groups = defaultdict(list)
    for spec, old, new in zip(seeds, before, after, strict=True):
        groups[spec["lobby"]].append(reward[new - 1] - reward[old - 1])
    bootstrap = settings["paired_bootstrap"]
    interval = paired_interval(groups, bootstrap["resamples"], bootstrap["seed"])
    result = dict(lock=lock, baseline=describe(before, reward), candidate=describe(after, reward),
                  delta=sum(map(sum, groups.values()))/(10*len(seeds)),
                  paired_95pct_ci=interval, promotion_supported=interval[0] > 0)
    write(folder / "results.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("launch", "score"))
    parser.add_argument("campaign", type=Path)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    if args.mode == "launch":
        launch(args.campaign, args.original)
    else:
        score(args.campaign / "confirmation")
