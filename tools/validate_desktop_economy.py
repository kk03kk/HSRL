"""Verify and activate a sealed unified economy policy using offline evidence."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from install_372_windows import PROJECT, write
from install_desktop_versions import activate, stage
from release_deployment import OfficialDeployment, ReleasePolicy, digest, read
from replay_desktop_decisions import replay


def prepare(source, deployment):
    reference = read(source / "decision-contract.json")
    registry = read(PROJECT / "deploy/37.2-v2.0.json")
    package = source / "V2.0.pt"
    helper = source / "unified_economy.py"
    fixtures = source / "decision-cases.npz"
    assert digest(package) == registry["policy"]["sha256"] == reference["policy_sha256"]
    assert digest(helper) == reference["code_sha256"]
    assert digest(fixtures) == reference["fixture_sha256"]
    desktop = ReleasePolicy(deployment.default_model(), deployment)
    engine = desktop.engine
    assert dict(engine.layout()) == reference["layout"]
    assert engine.server_rules_version() == reference["rules"]
    cards_hash = sha256("\n".join(engine.card_info(i)[0] for i in range(1, engine.N_CARDS)).encode()).hexdigest()
    rules_hash = sha256(engine.hsrl_config_json().encode()).hexdigest()
    assert cards_hash == reference["ordered_card_ids_sha256"]
    assert rules_hash == reference["rules_sha256"]
    sys.path.insert(0, str(source.resolve()))
    try:
        from unified_economy import UnifiedPolicy, load_head
    finally:
        sys.path.pop(0)
    from taverngym.entity_policy import EntityPolicy

    state = torch.load(package, map_location="cpu", weights_only=True)
    assert state["meta"]["source"] == reference["engine"] == registry["arena"]["engine"]
    assert state["policy"]["schema"] == registry["policy"]["schema"]
    assert state["policy"]["source_sha256"] == registry["checkpoint_sha256"]
    assert state["iteration"] == registry["iteration"] == 3680
    model_spec = deployment.model_spec(deployment.default_model())["model"]
    model = EntityPolicy(**model_spec).eval()
    for key in ("static_cards", "rule_cards"):
        assert torch.equal(getattr(model, key), state["model"][key])
    model.load_state_dict(state["model"], strict=True)
    head = load_head(model, state["policy"])
    assert {name:sha256(buf.numpy().tobytes()).hexdigest()
            for name,buf in head.named_buffers()} == reference["head_buffers"]
    wrapped = UnifiedPolicy(model, head).eval()
    with np.load(fixtures) as data:
        arrays = [data[k] for k in ("features", "cards", "legal")]
        inputs = [torch.from_numpy(a) for a in arrays]
        with torch.inference_mode():
            bare = model(*inputs)
            guided = wrapped(*inputs)
        assert torch.equal(bare.value, guided.value)
        assert torch.equal(bare.placement_logits, guided.placement_logits)
        legal = arrays[2]
        raw = bare.logits.numpy()
        corrected = guided.logits.numpy()
        assert np.array_equal(raw[~legal], corrected[~legal])
        np.testing.assert_allclose(raw[legal], data["raw"][legal], atol=1e-4, rtol=1e-5)
        np.testing.assert_allclose(corrected[legal], data["guided"][legal], atol=1e-4, rtol=1e-5)
        raw_moves = np.where(legal,raw,-np.inf).argmax(1)
        moves = np.where(legal,corrected,-np.inf).argmax(1)
        expected = np.where(legal,data["guided"],-np.inf).argmax(1)
        assert np.array_equal(moves, expected)
        diagnostic = [dict(case=case["case"], bare=engine.action_name(int(old)),
                           guided=engine.action_name(int(new)))
                      for case,old,new in zip(reference["cases"],raw_moves,moves,strict=True) if case["case"]]
        proof = dict(policy_sha256=digest(package), training_engine=reference["engine"],
                     desktop_engine=engine.build_info()["source_hash"], ordered_card_ids_sha256=cards_hash,
                     rules_sha256=rules_hash, code_sha256=digest(helper), cases=len(moves),
                     matching_actions=int((moves==expected).sum()), greedy_changes_from_bare=int((moves!=raw_moves).sum()),
                     max_legal_logit_error=float(np.max(np.abs(corrected[legal]-data["guided"][legal]))),
                     cases_from_audit=diagnostic)
    write(source/"V2.0-parity.json",proof)
    write(source/"model-export.json", {"V2.0":dict(
        sha256=proof["policy_sha256"], model=model_spec, engine=proof["training_engine"],
        iteration=state["iteration"], snapshot_sha256=registry["checkpoint_sha256"],
        policy_schema=state["policy"]["schema"])})
    return proof


def simulate(policy, seeds):
    results = []
    engine = policy.engine
    for seed in seeds:
        game = engine.Game(seed,engine.hsrl_config_json())
        decisions = 0
        for _ in range(15000):
            if game.is_over():
                break
            actionable = [seat for seat in range(8) if game.needs_action(seat)]
            if not actionable:
                raise RuntimeError("simulator stopped before the player placed")
            for seat in actionable:
                if game.is_over() or not game.needs_action(seat):
                    continue
                chosen = policy.action(game,seat) if seat == 0 else game.bot_action(seat)
                assert game.legal_mask(seat)[chosen]
                game.step(seat,chosen)
                decisions += seat == 0
        placement = game.placements()[0]
        assert (game.is_over() and not game.turn_limit_end and game.stopped_reason is None
                and not game.truncated_combats and 1 <= placement <= 8 and decisions > 5)
        results.append(dict(seed=seed,placement=placement,decisions=decisions,rounds=game.turn))
    return results


def verify_handoff(deployment, source):
    from client_match import play
    from hsrl_live import Runner
    from legacy_client.live.contracts import Binding
    from live_session import GAME_DIR

    runner = Runner(None,deployment)
    seen = {}
    cases = read(source/"decision-contract.json")["cases"]
    with np.load(source/"decision-cases.npz") as fixture:
        observations = {case["case"]: tuple(fixture[field][i].copy()
                        for field in ("features","cards","legal","guided","raw"))
                        for i,case in enumerate(cases) if case["case"] in {"02","03","04","05","09"}}

    def offline_transport(root, args):
        model = args.preloaded_policy.network
        assert model is runner.policy and model.name == "V2.0"
        assert model.policy_schema == "unified-economy-2"
        assert hasattr(model.model,"head")
        assert digest(args.checkpoint) == deployment.model_spec("V2.0")["sha256"]
        assert args.preloaded_policy.sha == digest(args.checkpoint)
        choices = []
        for case,(features,cards,legal,guided,bare) in sorted(observations.items()):
            bindings = [Binding(action=int(action), kind="offline-fixture") for action in np.flatnonzero(legal)]
            with patch("legacy_client.live.policy.encode", return_value=(features,cards)):
                picked = args.preloaded_policy.decide(dict(game_id="offline-"+case,revision=1,view={}),bindings)
            expected = int(np.where(legal,guided,-np.inf).argmax())
            without_head = int(np.where(legal,bare,-np.inf).argmax())
            assert picked.action == expected and picked.action != without_head
            assert picked.checkpoint_sha256 == args.preloaded_policy.sha
            choices.append(dict(case=case,bare=model.engine.action_name(without_head),
                                guided=model.engine.action_name(picked.action)))
        assert len(choices) == 5
        seen.update(model=model.name,schema=model.policy_schema,actions=model.engine.N_ACTIONS,
                    policy_sha256=args.preloaded_policy.sha,changed_fixture_decisions=choices)
        write(args.out/"batch-stop.json", {"results":[{"result":{"terminal":True}}]})
        return 0

    with (
        TemporaryDirectory() as tmp,
        patch("client_match.ROOT", Path(tmp)),
        patch("legacy_client.live.practical.autoplay", offline_transport),
    ):
        assert play(runner,GAME_DIR,"V2.0",1) == "已返回大厅"
    assert seen
    return seen


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("matches", nargs="+", type=Path)
    args = cli.parse_args()
    source = args.source.resolve()
    proof = prepare(source,OfficialDeployment.open())
    print("Windows score parity",proof["matching_actions"],"changed by the head",proof["greedy_changes_from_bare"],flush=True)
    candidate = stage(source,"V2.0")
    model = ReleasePolicy("V2.0",candidate)
    handoff = verify_handoff(candidate,source)
    replays = [replay(match,candidate,"V2.0",compare_head=True) for match in args.matches]
    simulations = simulate(model,(372258741,372258742,372258743))
    receipt = dict(parity=proof,controller_handoff=handoff,
                   archived_replays=replays,simulated_games=simulations)
    write(source/"offline-acceptance.json",receipt)
    activate(candidate)


if __name__ == "__main__":
    main()
