"""Evaluate and resume qualified 37.2 release policies in isolated Slurm runs."""

import argparse
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import taverngym as tg
from taverngym._core import WarbandBank
from taverngym.ppo_train import MODEL, UTILITY

from release_policy import STATIC, digest, load_model, read, write


FIELDS = {"mirror": 2, "warband": 1}


def training_assets(root, inputs):
    roster = read(root / "qualification.json")["roster"]
    out = root / "ppo-inputs"
    out.mkdir()
    assets = {}
    for label in ("BC", "B312"):
        spec = roster[label]
        source = spec["from"]
        assert digest(source["path"]) == source["sha256"]
        original = torch.load(source["path"], map_location="cpu", weights_only=False)
        meta = original["meta"]
        assert meta["model"] == MODEL and tuple(meta["placement_utility"]) == UTILITY
        state = load_model(root, read(root / "qualification.json"), label, "cpu").state_dict()
        assert all(torch.equal(state[key], original["model"][key]) for key in state.keys() - STATIC)
        payload = {**original, "model": state, "meta": {**meta, "source": tg.build_info()["source_hash"]}}
        if label == "B312":
            assert original["iteration"] == 312 and original["optimizer"]["state"]
            assert meta["initial_sha256"] == roster["BC"]["from"]["sha256"]
            payload["meta"]["initial_sha256"] = assets["BC"]["sha256"]
        path = out / (label + ".pt")
        torch.save(payload, path)
        assets[label] = {"sha256": digest(path), "original_sha256": source["sha256"],
                         "inference_sha256": spec["sha256"], "old_engine": source["native"]}
    history = read(inputs / "preflight.json")
    study = inputs.parent / "37.2-seven-seat-ppo-short-20261201"
    migration = read(study / "migration/receipt.json")
    admission_path = Path(migration["admission_path"])
    assert digest(admission_path) == migration["admission_sha256"]
    admission = read(admission_path)
    assert admission["approved"] and admission["sha256"] == assets["BC"]["original_sha256"]
    write(out / "admission.json", {**admission, "sha256": assets["BC"]["sha256"],
                                  "native_source": tg.build_info()["source_hash"],
                                  "release_migration_from": migration["admission_sha256"]})
    plan = {"seven": {"mixed": True, "bank": str(root / "banks/train.jsonl"), "seats": 7,
                      "start": 1, "level": 0, "mode": "continuous-t1"}}
    write(out / "arena.json", plan)
    write(out / "assets.json", {"models": assets, "source_preflight_sha256": digest(inputs / "preflight.json"),
                                "rules": history["rules"], "qualification_sha256": digest(root / "qualification.json"),
                                "scenario": "fresh 258741 game seeds, continued weights and optimizer"})


def warband(root, inputs, cohort, label):
    from evaluate import evaluate

    receipt = read(root / "qualification.json")
    manifest = root / cohort / "manifest.json"
    assert digest(manifest) == receipt["cohorts"][cohort]["manifest_sha256"]
    specs = read(manifest)["warband"]
    track_index = read(root / "banks/holdout-tracks.json")
    assert all(str(row["seed"]) not in track_index for row in specs)
    bank_path = root / "banks/holdout.jsonl"
    bank = WarbandBank(str(bank_path))
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    model = load_model(root, receipt, label, device)
    out = root / cohort / "warband"
    out.mkdir(parents=True, exist_ok=True)
    identity = {"cohort": cohort, "field": "warband", "label": label, "engine": receipt["engine"],
                "qualification_sha256": digest(root / "qualification.json"), "manifest_sha256": digest(manifest),
                "checkpoint_sha256": receipt["roster"][label]["sha256"], "bank_sha256": digest(bank_path),
                "device": torch.cuda.get_device_name(device), "torch": torch.__version__}
    rows = []
    for start in range(0, len(specs), 252):
        batch = specs[start:start + 252]
        partial = out / f"{label}-{start:04d}.json"
        if partial.exists():
            prior = read(partial)
            assert all(prior[key] == value for key, value in identity.items())
            part = prior["rows"]
        else:
            samples = [(row["seed"], row["lobby"]) for row in batch]
            part = evaluate(model, samples, bank, True, int(os.environ["SLURM_CPUS_PER_TASK"]), device, track_index)
            write(partial, {**identity, "rows": part})
        for row, spec in zip(part, batch, strict=True):
            assert all(row[key] == value for key, value in spec.items()) and row["initial_choice"]
            assert 1 <= row["rank"] <= 8 and row["warband"]["repeats"] == row["warband"]["live_tail_turns"] == 0
        rows.extend(part)
        print(cohort, "warband", label, len(rows), flush=True)
    write(out / (label + ".json"), {**identity, "rows": rows})


def summarize(root, inputs, cohort):
    receipt = read(root / "qualification.json")
    manifest = root / cohort / "manifest.json"
    assert digest(manifest) == receipt["cohorts"][cohort]["manifest_sha256"]
    labels = tuple(receipt["roster"])
    if cohort == "confirmation":
        selection = read(root / "selection/summary.json")
        labels = tuple(dict.fromkeys((*selection["ranking"][:2], "B24")))
    report = {"engine": receipt["engine"], "wheel_sha256": receipt["wheel_sha256"], "cohort": cohort,
              "manifest_sha256": digest(manifest), "panels": {}, "results": {}}
    rank_points = {}
    top_four = {}
    for field in FIELDS:
        specs = read(manifest)[field]
        lobbies = [row["lobby"] for row in specs]
        assert len(set(lobbies)) == 252 and len(specs) == receipt["cohorts"][cohort]["games_per_panel"]
        count = len(specs) // 252
        assert set(Counter(lobbies).values()) == {count}
        groups = np.argsort(lobbies, kind="stable").reshape(252, count)
        panel = report["panels"][field] = {}
        rank_points[field] = {}
        top_four[field] = {}
        opening = None
        for label in labels:
            path = root / cohort / field / (label + ".json")
            result = read(path)
            assert (result["cohort"], result["field"], result["label"], result["engine"]) == (cohort, field, label, receipt["engine"])
            assert result["manifest_sha256"] == digest(manifest)
            assert result["qualification_sha256"] == digest(root / "qualification.json")
            assert result["checkpoint_sha256"] == receipt["roster"][label]["sha256"]
            expected_key, expected_sha = ("bank_sha256", digest(root / "banks/holdout.jsonl")) if field == "warband" else (
                "opponent_sha256", receipt["roster"]["2713"]["sha256"])
            assert result[expected_key] == expected_sha
            rows = result["rows"]
            for row, spec in zip(rows, specs, strict=True):
                assert all(row[key] == value for key, value in spec.items()) and 1 <= row["rank"] <= 8
            starts = [row["initial_choice"] for row in rows]
            if opening is None:
                opening = starts
            assert starts == opening
            ranks = np.array([row["rank"] for row in rows])
            rank_points[field][label] = 100 * (8 - ranks[groups].mean(axis=1)) / 7
            top_four[field][label] = 100 * (ranks <= 4).mean()
            panel[label] = {"games": len(rows), "mean_rank": float(ranks.mean()), "top4_percent": float(top_four[field][label]),
                            "first_percent": float(100 * (ranks == 1).mean()), "ranks": dict(sorted(Counter(ranks.tolist()).items()))}
            report["results"][field + "/" + label] = digest(path)
    scores = {label: sum(weight * rank_points[field][label] for field, weight in FIELDS.items()) / sum(FIELDS.values())
              for label in labels}
    ranking = sorted(labels, key=lambda label: (-scores[label].mean(), label))
    leader = ranking[0] if cohort == "selection" else selection["ranking"][0]
    draws = np.random.default_rng(372258741).integers(252, size=(8192, 252))
    edge = .025 / (len(labels) - 1)
    deltas = {}
    for rival in labels:
        if rival == leader:
            continue
        delta = scores[leader] - scores[rival]
        deltas[rival] = {"delta": float(delta.mean()), "familywise_ci95": np.quantile(delta[draws].mean(axis=1), [edge, 1 - edge]).tolist()}
    report.update(ranking=ranking, weighted_scores={label: float(scores[label].mean()) for label in ranking},
                  selection_leader=leader, leader_comparisons=deltas)
    if cohort == "confirmation":
        promoted = leader == "B24" or (deltas["B24"]["delta"] >= 1 and all(row["familywise_ci95"][0] > 0 for row in deltas.values())
                                       and all(top_four[field][leader] - top_four[field]["B24"] >= -3 for field in FIELDS))
        report.update(promoted=promoted, deployment=leader if promoted else "B24")
    write(root / cohort / "summary.json", report)
    print(report["weighted_scores"], report.get("deployment"), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("inputs", type=Path)
    sub = cli.add_subparsers(dest="mode", required=True)
    sub.add_parser("training-assets")
    for mode in ("warband", "summary"):
        command = sub.add_parser(mode)
        command.add_argument("cohort", choices=("selection", "confirmation"))
        if mode == "warband":
            command.add_argument("label")
    args = vars(cli.parse_args())
    command = {"training-assets": training_assets, "warband": warband, "summary": summarize}[args.pop("mode")]
    torch.set_num_threads(4)
    command(**args)


if __name__ == "__main__":
    main()
