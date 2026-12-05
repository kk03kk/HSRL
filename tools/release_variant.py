"""Qualify a resumed 258741 PPO checkpoint and pair it with its parent."""

import argparse
from pathlib import Path

import numpy as np
import torch
from taverngym.entity_policy import EntityPolicy

from release_experiment import FIELDS, warband
from release_policy import STATIC, digest, engine_contract, load_model, opening_probe, read, score, write


LABEL = "B312-R2"


def prepare(root):
    qualification = read(root / "qualification.json")
    assert all(value == qualification[key] for key, value in engine_contract().items())
    train = root / "training"
    summary = read(train / "summary.json")
    config = summary["config"]
    assert summary["from_iteration"] == 1 and summary["iterations"] == 2 and config["source"] == qualification["engine"]
    seen = []
    for iteration in (1, 2):
        row = read(train / f"iteration-{iteration:03}.json")
        rollout, update = row["sampling"], row["optimization"]
        assert rollout["terminal_events"] == config["games"] and update["optimizer_steps"] > 0
        assert np.isfinite(update["after"]["kl"]) and 0 <= update["after"]["kl"] <= config["branch"]["rollback_kl"]
        seen.append({"iteration": iteration, "games": rollout["terminal_events"], "optimizer_steps": update["optimizer_steps"],
                     "kl": update["after"]["kl"], "rollout_sha256": rollout["rollout_sha256"]})
    assert seen[0]["rollout_sha256"] != seen[1]["rollout_sha256"]
    snapshot = train / "snapshot-002.pt"
    saved = torch.load(snapshot, map_location="cpu", weights_only=False)
    assert saved["iteration"] == 2 and saved["meta"] == config and saved["optimizer"]["state"]
    assert saved["next_game_seed"] == config["first_seed"] + 2 * config["games"]
    parent_assets = read(root / "ppo-inputs/assets.json")["models"]["B312"]
    assert config["branch"]["parent_sha256"] == parent_assets["sha256"]
    parent = load_model(root, qualification, "B312", "cpu")
    model = EntityPolicy(**config["model"]).eval()
    state = saved["model"]
    assert all(torch.equal(state[key], getattr(model, key)) for key in STATIC)
    assert all(torch.isfinite(value).all() for value in state.values())
    model.load_state_dict(state, strict=True)
    assert any(not torch.equal(value, parent.state_dict()[key]) for key, value in model.named_parameters())
    stage = root / "resumed-policy"
    (stage / "models").mkdir(parents=True)
    (stage / "banks").symlink_to(root / "banks", target_is_directory=True)
    for cohort in ("selection", "confirmation"):
        (stage / cohort).mkdir()
        (stage / cohort / "manifest.json").symlink_to(root / cohort / "manifest.json")
    (stage / "models/2713.pt").symlink_to(root / "models/2713.pt")
    bundle = stage / "models" / f"{LABEL}.pt"
    torch.save(model.state_dict(), bundle)
    spec = {"model": config["model"], "sha256": digest(bundle), "resume_checkpoint_sha256": digest(snapshot),
            "parent_sha256": parent_assets["inference_sha256"], "opening_actions": [opening_probe(model, s) for s in range(372, 380)]}
    write(stage / "qualification.json", {**qualification, "roster": {**qualification["roster"], LABEL: spec}})
    write(stage / "resume-proof.json", {"engine": qualification["engine"], "checkpoint": spec, "updates": seen,
                                        "checkpoint_next_seed": saved["next_game_seed"], "training_config": config})


def compare(root):
    stage = root / "resumed-policy"
    qualification = read(root / "qualification.json")
    alternate = read(stage / "qualification.json")
    plan = root / "selection/manifest.json"
    points = {}
    panels = {}
    for field, weight in FIELDS.items():
        spec = read(plan)[field]
        groups = np.argsort([row["lobby"] for row in spec], kind="stable").reshape(252, 2)
        panels[field] = {}
        for label, folder, receipt in (("B312", root, qualification), (LABEL, stage, alternate)):
            result = read(folder / "selection" / field / f"{label}.json")
            assert result["engine"] == qualification["engine"] and result["manifest_sha256"] == digest(plan)
            assert result["qualification_sha256"] == digest(folder / "qualification.json")
            assert result["checkpoint_sha256"] == receipt["roster"][label]["sha256"]
            for row, start in zip(result["rows"], spec, strict=True):
                assert all(row[key] == value for key, value in start.items())
            opening = [row["initial_choice"] for row in result["rows"]]
            if label == "B312":
                parent_opening = opening
            else:
                assert opening == parent_opening
            ranks = np.array([row["rank"] for row in result["rows"]])
            panels[field][label] = {"mean_rank": float(ranks.mean()), "top4": float((ranks <= 4).mean()),
                                    "first": float((ranks == 1).mean())}
            points[label] = points.get(label, 0) + weight * (8 - ranks[groups].mean(axis=1)) * 100 / (7 * sum(FIELDS.values()))
    delta = points[LABEL] - points["B312"]
    draws = np.random.default_rng(372258741).integers(252, size=(8192, 252))
    write(stage / "paired-summary.json", {"engine": qualification["engine"], "panels": panels,
                                           "manifest_sha256": digest(plan), "candidate": LABEL, "parent": "B312",
                                           "score_delta": float(delta.mean()), "paired_ci95": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("mode", choices=("prepare", "score", "compare"))
    args = cli.parse_args()
    torch.set_num_threads(4)
    if args.mode == "prepare":
        prepare(args.root)
    elif args.mode == "score":
        stage = args.root / "resumed-policy"
        torch.set_float32_matmul_precision("highest")
        score(stage, args.root, "selection", LABEL, "mirror")
        warband(stage, args.root, "selection", LABEL)
    else:
        compare(args.root)


if __name__ == "__main__":
    main()
