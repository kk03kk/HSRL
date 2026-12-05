"""Freeze a pure-main-model continuation from the verified 5513 cutoff."""

import argparse
from pathlib import Path

from evaluate_v13 import read, sha
import json


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main(root):
    root = root.resolve()
    audits = root.parent
    room = audits / "37.2-percentile-finale-20261205"
    campaign = audits / "37.2-v2.0-from4084-20261205"
    cutoff = campaign / "stage-03-cutoff"
    baseline = audits / "37.2-5513-headless-percentile-20261205" / "paired.json"
    original = read(cutoff / "sealed.json")
    release = read(room / "release.json")
    assert original["iteration"] == 5513 and original["rng_and_optimizer_preserved"]
    recorded = read(baseline)["headless_identity"]
    arena = release["arena"]
    assert recorded["main_model_only"] and recorded["iteration"] == original["iteration"]
    assert recorded["policy"] == original["policy_sha256"]
    assert recorded["bank"] == arena["holdout_bank_sha256"]
    assert recorded["seed_manifest"] == release["evaluation"]["seed_manifest_sha256"]

    parent = Path(original["checkpoint"])
    policy = cutoff / "final-policy.pt"
    assert sha(parent) == original["sha256"] and sha(policy) == original["policy_sha256"]
    promotion = campaign / "confirmation/seeds.json"
    project = root / "project"
    project.mkdir()
    (project / "artifacts").symlink_to(audits.parent, target_is_directory=True)
    (project / "deploy").mkdir()

    plan = root / "train-arena.json"
    write(plan, dict(seven=dict(bank=str(room / "pools/train.jsonl"), mixed=True, seats=7,
                                start=1, level=0, mode=arena["mode"])))
    recipe_path = root / "recipe.json"
    recipe = read(campaign / "stage-03/recipe.json")
    recipe.update(parent_iteration=original["iteration"], parent_sha256=original["sha256"],
                  next_game_seed=str(original["next_game_seed"]), engine=arena["engine"],
                  wheel_sha256=arena["wheel_sha256"], train_bank_sha256=arena["train_bank_sha256"])
    write(recipe_path, recipe)
    release.update(name="HSRL 37.2 PPO main-model-only", iteration=original["iteration"],
                   checkpoint=str(parent), checkpoint_sha256=original["sha256"],
                   next_game_seed=str(original["next_game_seed"]))
    release["policy"].update(path=str(policy), sha256=original["policy_sha256"])
    release["training"] = dict(
        policy_mode="main-model-only", train_pool_fraction=1.0, stop_at_focal_placement=True,
        recipe=recipe_path.name, recipe_sha256=sha(recipe_path),
        arena_plan=plan.name, arena_plan_sha256=sha(plan),
        protected_seed_manifest=dict(path=str(promotion), sha256=sha(promotion)),
        development_baseline=dict(path=str(baseline), sha256=sha(baseline)),
    )
    write(project / "deploy/37.2-headless.json", release)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    main(parser.parse_args().work)
