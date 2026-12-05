"""Export the independently accepted policy and verify its native PPO continuation."""

import argparse
from pathlib import Path

import torch
from taverngym.entity_policy import EntityPolicy
from taverngym.ppo_train import MODEL

from release_policy import digest, engine_contract, read, write


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def checked(path, expected):
    require(digest(path) == expected, f"Digest mismatch: {path}")


def export(root, previous):
    contract = engine_contract()
    summary = read(root / "public-eval/summary.json")
    migration = read(root / "parents/migration.json")
    lineage = summary["deployment"]
    require(summary["accepted_new_inputs"] and lineage in ("B24", "B312-R2"),
            "No independently accepted successor")
    require(migration["contract"] == contract, "Different native engine")
    manifest = root / "public-confirmation.json"
    checked(manifest, summary["manifest_sha256"])
    source = (root / "training-source.txt").read_text().strip()
    wheel, = (root / "wheels").glob("*.whl")
    wheel_sha = digest(wheel)
    require((root / "wheel.sha256").read_text().split()[0] == wheel_sha, "Different training wheel")
    folder = root / "release"
    folder.mkdir(exist_ok=True)
    round_num = migration.get("qualification_iteration", 4)
    total_rounds = round_num + migration.get("inherited_public_iterations", 0)
    roster = {}
    for label in ("B24", "B312-R2"):
        name = f"{label}-P{total_rounds}"
        snapshot = root / "training" / label / f"snapshot-{round_num:03}.pt"
        snapshot_hash = digest(snapshot)
        for panel in ("mirror", "warband"):
            evaluated = read(root / "public-eval" / label / (panel + ".json"))
            require(evaluated["checkpoint_sha256"] == snapshot_hash and evaluated["engine"] == contract["engine"]
                    and evaluated["manifest_sha256"] == summary["manifest_sha256"]
                    and len(evaluated["rows"]) == 1008 and evaluated["response"]["changed_probes"] > 0,
                    f"Unqualified {label} {panel} checkpoint")
        checkpoint = torch.load(snapshot, map_location="cpu", weights_only=False)
        require(checkpoint["meta"]["code_commit"] == source and checkpoint["meta"]["source"] == contract["engine"]
                and checkpoint["iteration"] == round_num and checkpoint["optimizer"]["state"],
                f"Different training lineage for {label}")
        model = EntityPolicy(**MODEL)
        for key in ("static_cards", "rule_cards"):
            require(torch.equal(getattr(model, key), checkpoint["model"][key]), "Different static features")
        model.load_state_dict(checkpoint["model"], strict=True)
        weights = folder / (name + ".pt")
        if weights.exists():
            prior = torch.load(weights, map_location="cpu", weights_only=True)
            require(prior.keys() == checkpoint["model"].keys()
                    and all(torch.equal(value, prior[k]) for k, value in checkpoint["model"].items()),
                    f"Existing release differs: {weights}")
        else:
            temp = weights.with_suffix(".partial")
            torch.save(model.state_dict(), temp)
            temp.replace(weights)
        roster[name] = dict(sha256=digest(weights), model=MODEL,
                            snapshot=str(snapshot.relative_to(root)), snapshot_sha256=snapshot_hash)
    name = f"{lineage}-P{total_rounds}"
    qualification = dict(**contract, banks_sha256=digest(root / "banks.sha256"), source_commit=source, wheel_sha256=wheel_sha, roster=roster,
                         cohorts={"confirmation":{"manifest_sha256":digest(manifest)}},
                         migration_sha256=digest(root / "parents/migration.json"))
    write(folder / "qualification.json", qualification)
    confirmation = dict(**{k:v for k,v in summary.items() if k != "deployment"}, deployment=name,
                        accepted_lineage=lineage, cohort="confirmation", engine=contract["engine"],
                        wheel_sha256=wheel_sha, independent_summary_sha256=digest(root / "public-eval/summary.json"))
    write(folder / "confirmation-summary.json", confirmation)
    old = read(previous / "deployment.json")
    checked(previous / old["catalog_path"], old["catalog_sha256"])
    catalog = root / "source/crates/taverngym/data/cards-37.2.json"
    require(read(catalog)["meta"]["release_identity_sha256"] == old["catalog_sha256"], "Unverified launch catalog")
    write(folder / "deployment.json", dict(format="hsrl.release_deployment.v2", model=name, lineage=lineage,
          client_build=old["client_build"], engine=contract["engine"], source_commit=source,
          checkpoint_sha256=roster[name]["sha256"], catalog_sha256=digest(catalog),
          qualification_sha256=digest(folder / "qualification.json"),
          confirmation_sha256=digest(folder / "confirmation-summary.json")))


def verify(root, previous):
    release = root / "release"
    decision = read(release / "deployment.json")
    contract = read(release / "qualification.json")
    checked(root / "banks.sha256", contract["banks_sha256"])
    for key, value in engine_contract().items():
        require(contract[key] == value, f"Different native contract: {key}")
    for name, key in (("qualification.json", "qualification_sha256"), ("confirmation-summary.json","confirmation_sha256")):
        checked(release / name, decision[key])
    outcome = read(release / "confirmation-summary.json")
    checked(root / "public-eval/summary.json", outcome["independent_summary_sha256"])
    checked(root / "public-confirmation.json", outcome["manifest_sha256"])
    checked(root / "parents/migration.json", contract["migration_sha256"])
    checked(root / "source/crates/taverngym/data/cards-37.2.json", decision["catalog_sha256"])
    require(outcome["deployment"] == decision["model"] and outcome["accepted_lineage"] == decision["lineage"],
            "Unexpected selected model")
    for label, candidate in contract["roster"].items():
        checked(release / (label + ".pt"), candidate["sha256"])
        checked(root / candidate["snapshot"], candidate["snapshot_sha256"])
    lineage = decision["lineage"]
    spec = contract["roster"][decision["model"]]
    checked(root / spec["snapshot"], spec["snapshot_sha256"])
    checked(release / (decision["model"] + ".pt"), decision["checkpoint_sha256"])
    training = root / "training" / lineage
    latest = torch.load(training / "latest.pt", map_location="cpu", weights_only=False)
    meta, iteration = latest["meta"], latest["iteration"]
    require(meta == read(training / "summary.json")["config"] and meta["source"] == contract["engine"]
            and meta["code_commit"] == contract["source_commit"] == (root / "training-source.txt").read_text().strip()
            and decision["checkpoint_sha256"] == spec["sha256"] and iteration >= int(Path(spec["snapshot"]).stem.split("-")[1])
            and len(latest["rollout_history"]) == iteration and latest["optimizer"]["state"]
            and latest["next_game_seed"] == meta["first_seed"] + iteration * meta["games"],
            "PPO resume metadata, history, seed or optimizer mismatch")
    snapshot = training / f"snapshot-{iteration:03}.pt"
    if snapshot.exists() and not snapshot.samefile(training / "latest.pt"):
        checked(snapshot, digest(training / "latest.pt"))
    print(f"qualified={decision['model']} engine={contract['engine']} resume={iteration}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("export","verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == "export":
        export(args.root, args.previous)
    verify(args.root, args.previous)
