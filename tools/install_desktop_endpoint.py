"""Register an evaluated pure PPO endpoint in the local Windows model selector."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "desktop"))
from release_deployment import OfficialDeployment, ReleasePolicy, digest


def install(registration, source, make_default):
    import torch

    campaign = json.loads(registration.read_bytes())
    result = campaign["result"]
    iteration = result["endpoint_iteration"]
    name = f"Research-{iteration}"
    if campaign["status"] != "completed" or digest(source) != result["policy_sha256"]:
        raise ValueError("Policy file differs from the completed campaign")
    weights = torch.load(source, map_location="cpu", weights_only=True)
    lineage = {"schema": "main-model-only", "source_sha256": result["checkpoint_sha256"]}
    if weights["iteration"] != iteration or weights["policy"] != lineage:
        raise ValueError("Endpoint or source checkpoint differs")
    deployment = OfficialDeployment.open()
    roster_path = deployment.root / "desktop-roster.json"
    original = roster_path.read_bytes()
    roster = json.loads(original)
    reference = campaign.get("desktop_reference")
    if reference is None:
        reference = {"name": f"Research-{campaign['parent_iteration']}", "sha256": campaign["parent_policy_sha256"]}
    else:
        contract = campaign["inference_contract"]
        if any(contract[key] != deployment.release[key] for key in ("ordered_card_ids_sha256", "layout")):
            raise ValueError("Training card order or action layout differs from the Windows bundle")
    compatible = roster["roster"][reference["name"]]
    if compatible.get("policy_schema") != lineage["schema"] or compatible["sha256"] != reference["sha256"]:
        raise ValueError("Installed compatibility reference differs")
    training_engine = campaign.get("engine", compatible["training_engine"])
    if training_engine != weights["meta"]["source"] or campaign.get("model", compatible["model"]) != compatible["model"]:
        raise ValueError("Registered training engine or model architecture differs")
    spec = dict(compatible, iteration=iteration, sha256=result["policy_sha256"], policy_lineage=lineage,
                training_engine=training_engine)
    if "inference_precision" in campaign:
        spec["inference_precision"] = campaign["inference_precision"]
    if name in roster["roster"] and roster["roster"][name] != spec:
        raise ValueError("Conflicting installed model")
    dest = deployment.root / f"{name}.pt"
    if not dest.exists():
        with tempfile.NamedTemporaryFile(dir=deployment.root, delete=False) as out:
            temp = Path(out.name)
        try:
            shutil.copyfile(source, temp)
            if digest(temp) != spec["sha256"]:
                raise IOError("Incomplete local copy")
            temp.rename(dest)
        finally:
            temp.unlink(missing_ok=True)
    roster["roster"][name] = spec
    if make_default:
        roster["default"] = name
    candidate = OfficialDeployment(deployment.root, deployment.windows, deployment.release, roster)
    ReleasePolicy(name, candidate)
    backup = ROOT / "runs/deployment/receipts" / f"desktop-roster-{digest(roster_path)}.json"
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        backup.write_bytes(original)
    if roster_path.read_bytes() != original:
        raise RuntimeError("Installed model list changed during verification")
    with tempfile.NamedTemporaryFile(dir=deployment.root, delete=False) as out:
        out.write((json.dumps(roster, ensure_ascii=False, indent=2) + "\n").encode())
        tmp = Path(out.name)
    try:
        os.replace(tmp, roster_path)
    finally:
        tmp.unlink(missing_ok=True)
    installed = OfficialDeployment.open()
    print(json.dumps(dict(default=installed.default_model(), policy=digest(dest), rollback=backup.name)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--default", action="store_true")
    args = parser.parse_args()
    install(args.registration, args.policy, args.default)
