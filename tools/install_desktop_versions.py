"""Install the registered version labels into the existing Windows inference bundle."""

import argparse
from dataclasses import replace
import os
from pathlib import Path
from shutil import copyfile

from install_372_windows import PROJECT, write
from release_deployment import OfficialDeployment, ReleasePolicy, digest, read


def unified_spec(deployment, source, label, registration, spec):
    policy = registration["policy"]
    proof_file = source / f"{label}-parity.json"
    proof = read(proof_file)
    helper = source / "unified_economy.py"
    if (spec["sha256"] != policy["sha256"] or spec["policy_schema"] != policy["schema"]
            or spec["engine"] != registration["arena"]["engine"]
            or proof["policy_sha256"] != spec["sha256"] or proof["training_engine"] != spec["engine"]
            or proof["desktop_engine"] != deployment.release["engine"]
            or proof["ordered_card_ids_sha256"] != deployment.release["ordered_card_ids_sha256"]
            or proof["rules_sha256"] != deployment.release["rules_sha256"]
            or proof["code_sha256"] != digest(helper) or proof["cases"] < 10
            or proof["matching_actions"] != proof["cases"] or proof["greedy_changes_from_bare"] < 1):
        raise ValueError(f"{label} 经济头的 Windows 等价回执不一致")
    name = f"unified-economy-{proof['code_sha256'][:12]}.py"
    installed = deployment.root / name
    if not installed.exists():
        draft = installed.with_suffix(".pending")
        copyfile(helper, draft)
        draft.replace(installed)
    if digest(installed) != proof["code_sha256"]:
        raise ValueError(f"{label} 经济头加载器副本不一致")
    return dict(spec, training_engine=spec["engine"], engine=deployment.release["engine"],
                economy_module=name, economy_module_sha256=proof["code_sha256"],
                training_parity_sha256=digest(proof_file))


def stage(source, default=None):
    deployment = OfficialDeployment.open()
    exported = read(source / "model-export.json")
    assert exported, "Model export is empty"
    roster = dict(deployment.local_models["roster"]) if deployment.local_models else {}
    for label, spec in exported.items():
        assert Path(label).name == label and label.startswith("V") and label[1:].replace(".", "").isdigit()
        registration = read(PROJECT / "deploy" / f"37.2-{label.lower()}.json")
        weights = source / f"{label}.pt"
        assert registration["name"] == label and spec["snapshot_sha256"] == registration["checkpoint_sha256"]
        assert spec["iteration"] == registration["iteration"] and digest(weights) == spec["sha256"]
        if spec.get("policy_schema"):
            spec = unified_spec(deployment, source, label, registration, spec)
        else:
            assert spec["engine"] == registration["engine"]
        if not spec.get("policy_schema") and spec["engine"] != deployment.release["engine"]:
            desktop = registration["desktop"]
            proof_path = source / f"{label}-parity.json"
            assert digest(proof_path) == desktop["trajectory_parity_sha256"]
            proof = read(proof_path)
            assert proof["identical_trajectory"] is True and proof["games"] > 0
            assert proof["engine"] == spec["engine"]
            assert proof["previous_engine"] == desktop["engine"] == deployment.release["engine"]
            spec = dict(spec, training_engine=spec["engine"], engine=desktop["engine"],
                        training_parity_sha256=desktop["trajectory_parity_sha256"])
        destination = deployment.root / weights.name
        if destination.exists():
            assert digest(destination) == spec["sha256"]
        else:
            os.link(weights, destination)
        roster[label] = spec

    default = default or next(reversed(exported))
    assert default in roster
    manifest = {"schema":1, "engine":deployment.release["engine"],
                "qualification_sha256":deployment.windows["qualification_sha256"], "default":default, "roster":roster}
    candidate = replace(deployment, local_models=manifest)
    for label in exported:
        model = ReleasePolicy(label, candidate)
        engine = model.engine
        game = engine.Game(372258741, engine.hsrl_config_json())
        game.step(0, model.action(game))
    return candidate


def activate(candidate):
    write(candidate.root / "desktop-roster.json", candidate.local_models)
    active = OfficialDeployment.open()
    assert active.root == candidate.root and active.local_models == candidate.local_models
    assert active.models() == candidate.models() and active.default_model() == candidate.default_model()
    print(active.models(), active.default_model(), active.root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--default")
    args = parser.parse_args()
    activate(stage(args.source, args.default))
