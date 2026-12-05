"""Validate a registered V2.1 midpoint against the Windows live policy before activation."""
import argparse
from dataclasses import replace
import gzip
import hashlib
import json
from itertools import islice
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from unittest.mock import patch

import numpy as np

from install_372_windows import PROJECT, write
from install_desktop_versions import activate
from release_deployment import OfficialDeployment, ReleasePolicy, digest, read
from replay_desktop_decisions import replay
from validate_desktop_economy import simulate


def stage(source, label, proof_dir, deployment):
    receipt = read(source / "receipt.json")
    registry = read(PROJECT / "deploy/37.2-v2.1.json")
    entry, = [r for r in registry["research_candidates"] if r["policy_sha256"] == receipt["policy_sha256"]]
    lineage = {k: entry[k] for k in ("schema", "variant", "weights", "parents")}
    assert all(receipt[k] == v for k, v in lineage.items())
    assert entry["engine"] == receipt["engine"] == registry["arena"]["engine"]
    assert Path(label).name == label and label not in ("", ".", "..")
    source_model = source / (entry["variant"] + ".pt")
    contract = read(proof_dir / "training-contract.json")
    assert digest(source_model) == entry["policy_sha256"] == contract["policy_sha256"]
    assert contract["engine"] == entry["engine"]
    assert contract["layout"] == deployment.release["layout"]
    assert contract["rules"] == deployment.release["rules"]
    assert contract["rules_sha256"] == deployment.release["rules_sha256"]
    assert contract["cards"] == deployment.release["ordered_card_ids_sha256"]
    assert contract["fixture_sha256"] == digest(source / "cpu-parity.npz")
    assert contract["states_sha256"] == digest(proof_dir / "states.jsonl.gz")
    reference = deployment.model_spec("V2.0")["model"]
    spec = dict(model=reference, sha256=entry["policy_sha256"], engine=deployment.release["engine"],
                training_engine=entry["engine"], iteration=entry["parents"][-1]["iteration"],
                policy_schema=entry["schema"], policy_lineage=lineage, training_parity_sha256=digest(proof_dir / "training-contract.json"))
    dest = deployment.root / f"{label}.pt"
    if not dest.exists():
        with NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
            draft = Path(stream.name)
        try:
            copyfile(source_model, draft)
            assert digest(draft) == spec["sha256"]
            draft.rename(dest)
        finally:
            draft.unlink(missing_ok=True)
    if digest(dest) != spec["sha256"]:
        raise ValueError(f"{label} 已存在其他权重")
    manifest = dict(deployment.local_models)
    manifest.update(default=label, roster={**manifest["roster"], label:spec})
    return replace(deployment, local_models=manifest)


def parity(policy, source, proof_dir):
    tg = policy.engine
    contract = read(proof_dir / "training-contract.json")
    names = "\n".join(tg.action_name(i) for i in range(tg.N_ACTIONS))
    assert hashlib.sha256(names.encode()).hexdigest() == contract["actions"]
    assert contract["obs"] == [tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS]
    assert not hasattr(policy.model, "head") and policy.policy_schema == "main-model-only"
    max_delta = 0.0
    with np.load(source / "cpu-parity.npz") as ref, gzip.open(proof_dir / "states.jsonl.gz", "rt") as stream:
        n = len(ref["actions"])
        assert n == read(source / "receipt.json")["parity_states"]
        for i, line in enumerate(islice(stream, n)):
            row = json.loads(line)
            game = tg.Game.from_json(json.dumps(row["state"]))
            seat = row["seat"]
            f, c = game.observe(seat)
            f = np.frombuffer(f, "<f4").copy()
            c = np.frombuffer(c, "<i4").copy()
            mask = np.frombuffer(game.legal_mask(seat), "u1").astype(bool)
            assert np.array_equal(f, ref["features"][i]) and np.array_equal(c, ref["cards"][i])
            assert np.array_equal(mask, ref["mask"][i])
            scores = policy.scores(f, c, mask).numpy()
            assert scores.argmax() == ref["actions"][i] and mask[scores.argmax()]
            max_delta = max(max_delta, float(np.max(np.abs(scores[mask] - ref["legal_scores"][i,mask]))))
        assert i + 1 == n and max_delta < 0.001
    return dict(states=n, matching_encoded_states=n, matching_actions=n, max_legal_logit_delta=max_delta)


def handoff(deployment, label, source):
    from client_match import play
    from hsrl_live import Runner
    from legacy_client.live.contracts import Binding
    from live_session import GAME_DIR

    runner = Runner(None, deployment)
    receipt = {}

    def transport(root, args):
        bridge = args.preloaded_policy
        assert bridge.network is runner.policy and bridge.policy_id == label
        assert bridge.sha == digest(args.checkpoint) == deployment.model_spec(label)["sha256"]
        with np.load(source / "cpu-parity.npz") as ref:
            for i, expected in enumerate(ref["actions"]):
                bindings = [Binding(action=int(a), kind="offline") for a in np.flatnonzero(ref["mask"][i])]
                snapshot = dict(game_id="offline", revision=i, view={})
                with patch("legacy_client.live.policy.encode", return_value=(ref["features"][i],ref["cards"][i])):
                    decision = bridge.decide(snapshot, bindings)
                assert decision.action == expected and decision.checkpoint_sha256 == bridge.sha
            receipt.update(policy_sha256=bridge.sha, decisions=len(ref["actions"]))
        write(args.out / "batch-stop.json", dict(results=[dict(result=dict(terminal=True))]))
        return 0

    with TemporaryDirectory() as tmp, patch("client_match.ROOT", Path(tmp)), patch("legacy_client.live.practical.autoplay", transport):
        assert play(runner, GAME_DIR, label, 1) == "已返回大厅"
    return receipt


def main(args):
    current = OfficialDeployment.open()
    candidate = stage(args.source, args.label, args.proof_dir, current)
    model = ReleasePolicy(args.label, candidate)
    proof = parity(model, args.source, args.proof_dir)
    archived = [replay(match, candidate, args.label) for match in args.matches]
    sims = simulate(model, (372258741, 372258742, 372258743))
    result = dict(label=args.label, previous_default=current.default_model(), desktop_engine=model.engine.build_info()["source_hash"],
                  training_engine=candidate.model_spec(args.label)["training_engine"], policy_sha256=candidate.model_spec(args.label)["sha256"],
                  parity=proof, controller_handoff=handoff(candidate,args.label,args.source), archived_replays=archived, simulated_games=sims)
    write(args.proof_dir / "offline-acceptance.json", result)
    if args.activate:
        if OfficialDeployment.open().local_models != current.local_models:
            raise RuntimeError("验证期间活动候选清单发生变化")
        activate(candidate)
    print(args.label, proof, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("proof_dir", type=Path)
    parser.add_argument("matches", type=Path, nargs="+")
    parser.add_argument("--label", default="V2.1-M6984-7729")
    parser.add_argument("--activate", action="store_true")
    main(parser.parse_args())
