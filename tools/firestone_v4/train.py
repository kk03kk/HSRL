"""Run bounded v4 PPO preflight or resume a separately approved production segment."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import os
import sys

import taverngym as tg
from taverngym.bc_train import json_file, save
from taverngym.warband import Fields
import torch

from ppo_firestone_night import check_rounds, frozen_trainer, sha, verify_state


ROOT = Path.cwd()
AUDITS = ROOT.parent
NIGHT = AUDITS / "37.2-firestone-night-20261203"
RELEASE = AUDITS / "37.2-official-258741-SgCc8Jbh"
GPU = "NVIDIA H100 NVL"


def read(path):
    return json.loads(path.read_bytes())


def verify_environment(plan, arm, *, restore_only=False):
    engine = tg.build_info()["source_hash"]
    wheel = read(ROOT / "wheel.json")
    package = ROOT / "package/taverngym"
    assert Path(tg.__file__).resolve().parent == package
    assert sha(package / "_core.abi3.so") == wheel["native_sha256"] and sha(Path(wheel["wheel"])) == wheel["sha256"]
    assert engine != plan["base_source"] and tg.build_is_current(str(ROOT / "source"))
    assert (tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS) == (4131, 130, 335)
    assert torch.cuda.device_count() == 1
    device = torch.cuda.get_device_properties(0)
    if restore_only:
        assert device.name.startswith(GPU) and device.total_memory >= 40 * 1024**3
    else:
        assert device.name == GPU and device.total_memory >= 90 * 1024**3
    assert len(plan["rewards"][arm]) == 8
    return engine


def make_command(output, arena, config, stop_after, seconds):
    branch = config["branch"]
    flags = ["ppo_train", "train", "--resume", "--out", str(output), "--resident-rollout",
             "--init", str(RELEASE / "parents/BC.pt"), "--admission", str(RELEASE / "parents/admission.json"),
             "--parent", str(RELEASE / "parents/B312-R2.pt"), "--parent-sha256", branch["parent_sha256"],
             "--parent-engine", branch["parent_engine"], "--code-commit", config["code_commit"],
             "--arena-plan", str(arena), "--expected-gpu", GPU, "--stop-after", str(stop_after)]
    if config["defer_metrics"]:
        flags.append("--defer-metrics")
    for key in ("first_seed", "seed", "games", "concurrent", "workers", "iterations", "snapshot_every",
                "precision", "minibatch", "microbatch", "policy_batch_size", "kl_check_every", "bc_kl_scale", "lr_scale"):
        flags.extend(("--" + key.replace("_", "-"), str(config[key])))
    for key in ("temperature", "target_kl", "rollback_kl", "continuation_lr"):
        flags.extend(("--" + key.replace("_", "-"), str(branch[key])))
    flags.extend(("--entropy-coef", str(branch["entropy"])))
    if seconds:
        flags.extend(("--time-budget-seconds", str(seconds)))
    return flags


def verify_checkpoint_only(trainer, checkpoint, latest, state, plan, config, identity, arm, *, provisional=False):
    smoke = read(ROOT / "bank-smoke.json")
    assert smoke["parallel_replay_identical"] and smoke["engine"]["source_hash"] == config["source"]
    if not provisional:
        bank_result = read(ROOT / "bank-assessment.json")
        assert bank_result["passed"] and bank_result["new"]["engine"] == config["source"]
    parent = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["rollout_history"] == parent["rollout_history"]
    model = trainer.make_model(state["model"], config["policy_batch_size"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["branch"]["continuation_lr"],
                                  weight_decay=0, fused=True)
    optimizer.load_state_dict(state["optimizer"])
    saved = optimizer.state_dict()
    assert saved["param_groups"] == parent["optimizer"]["param_groups"]
    for key, value in model.state_dict().items():
        assert torch.equal(value.cpu(), parent["model"][key])
    for key, fields in saved["state"].items():
        for name, value in fields.items():
            assert torch.equal(value.cpu(), parent["optimizer"]["state"][key][name])
    torch.random.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    assert torch.equal(torch.random.get_rng_state(), parent["torch_rng"])
    assert torch.equal(torch.cuda.get_rng_state(), parent["cuda_rng"])
    assert state["iteration"] == plan["parent_iteration"]
    immutable = latest.with_name(f"snapshot-{state['iteration']}.pt")
    if not immutable.exists():
        os.link(latest, immutable)
    assert sha(immutable) == sha(latest)
    receipt = {"ready": not provisional, "selected": arm, "engine": config["source"], "base_iteration": state["iteration"],
               "iteration": state["iteration"], "checkpoint": str(immutable), "checkpoint_sha256": sha(immutable),
               "next_seed": state["next_game_seed"], "parent_sha256": plan["parent_sha256"],
               "bank_sha256": identity["seven"]["bank_sha256"], "wheel_sha256": read(ROOT/"wheel.json")["sha256"],
               "plan_sha256": sha(ROOT/"plan.json"), "optimizer_states_verified": len(saved["state"]),
               "optimizer_updates_executed": 0, "model_tensors_verified": len(state["model"]),
               "restore_device": torch.cuda.get_device_name(),
               "independent_seed_manifest_sha256": sha(ROOT/"independent-seeds.json"),
               "job": os.getenv("SLURM_JOB_ID")}
    json_file(ROOT / ("preflight-restore.json" if provisional else "preflight.json"), receipt)
    print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("A", "B"))
    parser.add_argument("stage", choices=("verify", "smoke", "probe", "segment"))
    parser.add_argument("--launch-approved", action="store_true")
    parser.add_argument("--restore-receipt-only", action="store_true")
    args = parser.parse_args()
    plan = read(ROOT / "plan.json")
    if args.restore_receipt_only and (args.stage != "verify" or not plan.get("separate_production_checkpoint")):
        parser.error("A preliminary restore receipt is only available for a fenced production checkpoint")
    if args.stage == "verify":
        assert args.arm == plan["approved_plan_reward"]
    if args.stage == "segment":
        if not args.launch_approved:
            parser.error("Long-training submission requires explicit confirmation")
        select = read(ROOT / "preflight.json")
        assert select["ready"] and select["selected"] == args.arm and select["plan_sha256"] == sha(ROOT / "plan.json")
    engine = verify_environment(plan, args.arm, restore_only=args.stage == "verify")
    origin = read(NIGHT / "endpoint.json")
    checkpoint = Path(origin["checkpoint"])
    original_config = read(NIGHT / "training/summary.json")["config"]
    assert (origin["iteration"], origin["sha256"]) == (plan["parent_iteration"], plan["parent_sha256"])
    assert original_config["source"] == plan["base_source"] and str(torch.__version__) == original_config["torch"]
    assert sha(checkpoint) == origin["sha256"]
    trainer = frozen_trainer(NIGHT / "ppo_train.frozen.py", read(NIGHT / "37.2-firestone-night.json"),
                             read(AUDITS / "37.2-reward-mainline-20261202/mean/inheritance.json"))
    assert list(trainer.UTILITY) == plan["rewards"]["A"] == original_config["placement_utility"]
    trainer.UTILITY = tuple(plan["rewards"][args.arm])
    assert trainer.MODEL == original_config["model"] and trainer.RECIPE == original_config["recipe"]
    arena = ROOT / "banks/train-arena.json"
    identity = Fields(arena).identity
    assert identity["seven"]["bank_sha256"] == read(ROOT / "banks/train.json")["sha256"]
    config = deepcopy(original_config)
    config.update(source=engine, code_commit=plan["project_commit"], placement_utility=list(trainer.UTILITY))
    config["branch"]["arena_plan"] = identity
    for key, value in plan["recipe"].items():
        assert value == (config if key=="kl_check_every" else config["branch"])[key]
    assert config["games"] == config["concurrent"] == config["policy_batch_size"] == plan["games_per_update"]
    production = plan.get("separate_production_checkpoint", False) and args.stage in ("verify", "segment")
    output = (ROOT / "production" if production else ROOT) / args.arm
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    if not latest.exists():
        assert args.stage in ("verify", "smoke")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        verify_state(state, origin["iteration"], origin["next_seed"], original_config)
        state["meta"] = config
        save(latest, state)
        json_file(output / "inheritance.json", {
            "parent": origin["sha256"], "iteration": origin["iteration"], "next_seed": origin["next_seed"],
            "inherited": ["model", "optimizer", "rollout_history", "torch_rng", "cuda_rng"],
            "payload_sha256": sha(latest), "source": engine, "arena": identity, "utility": list(trainer.UTILITY),
        })
    state = torch.load(latest, map_location="cpu", weights_only=False)
    start, next_seed = state["iteration"], state["next_game_seed"]
    verify_state(state, start, next_seed, config)
    if args.stage == "verify":
        verify_checkpoint_only(trainer, checkpoint, latest, state, plan, config, identity, args.arm,
                               provisional=args.restore_receipt_only)
        return
    del state
    cap = origin["iteration"] + {"smoke": 2, "probe": plan["probe_rounds"],
                                  "segment": plan["segment_target_rounds"]}[args.stage]
    if start == cap:
        print(f"{args.stage} already ended at {cap}", flush=True)
        return
    assert start < cap <= config["iterations"]
    if args.stage == "probe":
        assert start >= origin["iteration"] + 2
    if args.stage == "segment":
        assert start >= select["iteration"]
        assert select["wheel_sha256"] == read(ROOT / "wheel.json")["sha256"]
        assert select["bank_sha256"] == identity["seven"]["bank_sha256"]
        if start == select["iteration"]:
            assert sha(latest) == select["checkpoint_sha256"]
    input_digest = sha(latest)
    seconds = plan["long_segment_seconds"] if args.stage == "segment" else None
    argv = make_command(output, arena, config, cap, seconds)
    print(json.dumps({"stage": args.stage, "start": start, "seed": next_seed, "sha256": input_digest}), flush=True)
    sys.argv = argv
    trainer.train(trainer.parse())
    summary = read(output / "summary.json")
    end = summary["iterations"]
    assert start < end and summary["from_iteration"] == start and summary["config"] == config
    assert summary["reason"] == ("target_iterations" if args.stage != "segment" or end == cap
                                 else "segment_time_budget")
    check_rounds(output, start, end, config["first_seed"], config["games"], config)
    state = torch.load(latest, map_location="cpu", weights_only=False)
    next_seed = next_seed + (end - start) * config["games"]
    verify_state(state, end, next_seed, config)
    snapshot = output / f"snapshot-{end}.pt"
    if not snapshot.exists():
        os.link(latest, snapshot)
    assert sha(snapshot) == sha(latest)
    receipt = {"stage": args.stage, "arm": args.arm, "start": start, "end": end, "next_seed": next_seed,
               "checkpoint": str(snapshot), "checkpoint_sha256": sha(snapshot), "input_sha256": input_digest,
               "summary": summary["elapsed_seconds"], "job": os.getenv("SLURM_JOB_ID"), "source": engine}
    json_file(output / f"{args.stage}-{end}.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
