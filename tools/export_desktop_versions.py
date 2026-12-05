"""Export registered full checkpoints as verified inference-only weights."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import taverngym as tg
from taverngym.entity_policy import EntityPolicy
import torch


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("registries", nargs="+", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    roster = {}
    for registry in args.registries:
        item = json.loads(registry.read_bytes())
        label = item["name"]
        assert Path(label).name == label and label not in roster and label not in ("", ".", "..")
        source = args.project / item["checkpoint"]
        assert digest(source) == item["checkpoint_sha256"]
        if proof := item.get("desktop"):
            parity_path = args.project / proof["trajectory_parity"]
            assert digest(parity_path) == proof["trajectory_parity_sha256"]
            parity = json.loads(parity_path.read_bytes())
            assert parity["engine"] == item["engine"] and parity["previous_engine"] == proof["engine"]
            assert parity["identical_trajectory"] is True and parity["games"] > 0
            copyfile(parity_path, args.out / f"{label}-parity.json")
        baseline = item.get("baseline", {})
        if "receipt_sha256" in baseline:
            evidence = args.project / baseline["audit"] / baseline["receipt"]
            assert digest(evidence) == baseline["receipt_sha256"]
            score = json.loads(evidence.read_bytes())["candidate"]
            assert score["iteration"] == item["iteration"] and score["checkpoint_sha256"] == item["checkpoint_sha256"]
            assert score["games"] == baseline["games"] and score["hsrl_score"] == baseline["hsrl_score"]
        state = torch.load(source, map_location="cpu", weights_only=False)
        assert state["iteration"] == item["iteration"]
        assert state["next_game_seed"] == item["next_game_seed"]
        assert state["meta"]["source"] == item["engine"] == tg.build_info()["source_hash"]
        assert len(state["optimizer"]["state"]) == 127
        model = EntityPolicy(**state["meta"]["model"])
        for key in ("static_cards", "rule_cards"):
            assert torch.equal(getattr(model, key), state["model"][key])
        model.load_state_dict(state["model"], strict=True)
        target = args.out / f"{label}.pt"
        draft = target.with_suffix(".partial")
        torch.save(model.state_dict(), draft)
        copied = torch.load(draft, map_location="cpu", weights_only=True)
        assert all(torch.equal(copied[k], value) for k, value in state["model"].items())
        draft.replace(target)
        roster[label] = {"sha256":digest(target), "model":state["meta"]["model"],
                         "engine":item["engine"], "iteration":item["iteration"],
                         "snapshot_sha256":item["checkpoint_sha256"]}
    (args.out / "model-export.json").write_text(json.dumps(roster,indent=2) + "\n",encoding="utf8")
    print(roster,flush=True)


if __name__ == "__main__":
    main()
