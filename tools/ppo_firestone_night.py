"""Resume a frozen Firestone PPO checkpoint across sequential Slurm allocations."""

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from math import isfinite
import os
from pathlib import Path
import sys
from time import time
import zipfile

import taverngym as tg
from taverngym.bc_train import json_file, save
from taverngym.warband import Fields
import torch


GPU = "NVIDIA H100 NVL"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_wheel(release, expected):
    checksum, path = (release / "wheel.sha256").read_text().split()
    assert checksum == expected == sha(Path(path))
    package = Path(tg.__file__).resolve().parent
    assert package == release / "package/taverngym"
    with zipfile.ZipFile(path) as archive:
        installed = package / "_core.abi3.so"
        assert sha(installed) == hashlib.sha256(archive.read("taverngym/_core.abi3.so")).hexdigest()


def frozen_trainer(source, recipe, inheritance):
    assert sha(source) == recipe["trainer_sha256"] == inheritance["trainer_sha256"]
    src = source.read_text(encoding="utf-8")
    for expr in ('tuple(meta["placement_utility"])', 'tuple(receipt["placement_utility"])',
                 'tuple(parent["meta"]["placement_utility"])'):
        token = expr + " != UTILITY"
        assert src.count(token) == 1
        src = src.replace(token, expr + " != " + repr(tuple(inheritance["original"])))
    assert src.count("MODEL = {") == 1
    src = src.replace("MODEL = {", "UTILITY = " + repr(tuple(inheritance["reward"])) + "\nMODEL = {", 1)
    assert hashlib.sha256(src.encode()).hexdigest() == inheritance["effective_training_source_sha256"]
    spec = importlib.util.spec_from_file_location("hsrl_night_frozen_ppo", source)
    trainer = importlib.util.module_from_spec(spec)
    exec(compile(src, str(source), "exec"), vars(trainer))
    return trainer


def verify_state(state, iteration, next_seed, metadata):
    assert state["meta"] == metadata and state["iteration"] == iteration
    assert state["next_game_seed"] == next_seed == metadata["first_seed"] + iteration * metadata["games"]
    assert len(state["rollout_history"]) == iteration and len(state["optimizer"]["state"]) == 127
    for name in ("torch_rng", "cuda_rng"):
        assert state[name].dtype == torch.uint8 and state[name].numel() > 0


def check_rounds(output, start, end, first_seed, games, config):
    for iteration in range(start + 1, end + 1):
        row = read(output / f"iteration-{iteration:03}.json")
        s, o = row["sampling"], row["optimization"]
        assert row["iteration"] == iteration
        low = first_seed + (iteration - 1) * games
        assert s["seed_range"] == [low, low + games] and s["terminal_events"] == games
        assert set(s["fields"]) == {"seven"} and s["fields"]["seven"]["games"] == games
        counts = s["fields"]["seven"]["warband"]
        assert counts["frames"] > 0 and counts["live_tail_turns"] == counts["repeats"] == 0
        assert o["optimizer_steps"] > 0 and o["lr"] == config["branch"]["continuation_lr"]
        assert all(isfinite(o[key]) for key in ("loss", "entropy", "max_grad_norm"))
        assert o["before"]["log_ratio_rms"] <= .03 and o["before"]["max_abs_log_ratio"] <= .15
        assert 0 <= o["after"]["kl"] <= config["branch"]["rollback_kl"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("stage", type=int, choices=(1, 2, 3))
    parser.add_argument("--smoke", action="store_true")
    cli = parser.parse_args()
    root = cli.run.resolve()
    audits = root.parent
    project = audits.parents[1]
    release = audits / "37.2-official-258741-SgCc8Jbh"
    reward = audits / "37.2-reward-mainline-20261202"
    recipe_path = root / "37.2-firestone-night.json"
    recipe, banks = read(recipe_path), read(root / "banks.json")
    preflight = read(audits / "37.2-firestone-kl-preflight-20261203/receipt.json")
    assert preflight["identical"] and preflight["recipe_sha256"] == sha(recipe_path)
    assert preflight["parent"] == recipe["parent_sha256"] and preflight["temperature"] == recipe["temperature"]
    assert [r["frequency"] for r in preflight["runs"]] == [1, recipe["kl_check_every"]]
    device = torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count() == 1 and device.name == GPU and device.total_memory >= 90 * 1024**3

    frozen_parent = project / recipe["parent"]
    parent = read(frozen_parent)
    launch = read(frozen_parent.with_name("runtime-audit.json"))
    origin = Path(parent["checkpoint"])
    assert sha(origin) == recipe["parent_sha256"] == parent["sha256"]
    assert parent["iteration"] == recipe["parent_iteration"]
    prior_config = read(frozen_parent.parent / "training/summary.json")["config"]
    assert tg.build_info()["source_hash"] == prior_config["source"] == banks["engine"]
    assert (tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS) == (4131, 130, 335)
    assert str(torch.__version__) == prior_config["torch"]
    verify_wheel(release, launch["wheel_sha256"])
    trainer = frozen_trainer(root / "ppo_train.frozen.py", recipe, read(reward / "mean/inheritance.json"))
    assert trainer.RECIPE == prior_config["recipe"] and trainer.MODEL == prior_config["model"]
    assert tuple(prior_config["placement_utility"]) == trainer.UTILITY

    config = deepcopy(prior_config)
    config["kl_check_every"] = recipe["kl_check_every"]
    branch = config["branch"]
    branch["temperature"] = recipe["temperature"]
    assert branch["target_kl"] == recipe["target_kl"] and branch["rollback_kl"] == recipe["rollback_kl"]
    arena = project / banks["audit"] / banks["training"]["arena_plan"]
    identity = Fields(arena).identity
    assert identity == branch["arena_plan"] == launch["arena"]
    assert set(identity) == {"seven"} and identity["seven"]["bank_sha256"] == banks["training"]["bank_sha256"]
    assert config["games"] == config["concurrent"] == config["policy_batch_size"] == 256
    assert config["actors"] == 1 and config["resident_rollout"] and not config["sample_only"]

    run = root / "smoke" if cli.smoke else root
    if not cli.smoke:
        smoke = read(root / "smoke/stage-2.json")
        assert smoke["iteration"] == parent["iteration"] + 2
        assert smoke["recipe_sha256"] == sha(recipe_path)
    output = run / "training"
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    receipt_path = run / f"stage-{cli.stage}.json"
    assert not receipt_path.exists()
    if cli.stage == 1:
        assert not latest.exists()
        state = torch.load(origin, map_location="cpu", weights_only=False)
        start, next_seed, input_sha = parent["iteration"], parent["next_seed"], parent["sha256"]
        verify_state(state, start, next_seed, prior_config)
        state["meta"] = config
        save(latest, state)
    else:
        previous = read(run / f"stage-{cli.stage - 1}.json")
        assert previous["stage"] == cli.stage - 1 and previous["recipe_sha256"] == sha(recipe_path)
        start, next_seed, input_sha = previous["iteration"], previous["next_seed"], previous["sha256"]
        assert latest.samefile(Path(previous["checkpoint"])) and sha(latest) == input_sha
        state = torch.load(latest, map_location="cpu", weights_only=False)
        verify_state(state, start, next_seed, config)
    del state

    command = ["ppo_train", "train", "--resume", "--out", str(output), "--resident-rollout",
               "--init", str(release / "parents/BC.pt"), "--admission", str(release / "parents/admission.json"),
               "--parent", str(release / "parents/B312-R2.pt"), "--parent-sha256", branch["parent_sha256"],
               "--parent-engine", branch["parent_engine"], "--code-commit", config["code_commit"],
               "--arena-plan", str(arena), "--expected-gpu", GPU]
    if config["defer_metrics"]:
        command.append("--defer-metrics")
    for key in ("first_seed", "seed", "games", "concurrent", "workers", "iterations", "snapshot_every",
                "precision", "minibatch", "microbatch", "policy_batch_size", "kl_check_every", "bc_kl_scale", "lr_scale"):
        command.extend(("--" + key.replace("_", "-"), str(config[key])))
    for key in ("temperature", "target_kl", "rollback_kl", "continuation_lr"):
        command.extend(("--" + key.replace("_", "-"), str(branch[key])))
    command.extend(("--entropy-coef", str(branch["entropy"])))
    if cli.smoke:
        command.extend(("--stop-after", str(start + 1)))
    else:
        seconds = int(int(os.environ["HSRL_ROUND_CUTOFF_UNIX"]) - time())
        assert seconds > 0
        command.extend(("--time-budget-seconds", str(seconds)))
    print(json.dumps(dict(stage=cli.stage, smoke=cli.smoke, start=start, next_seed=next_seed,
                          input_sha256=input_sha, node=os.environ.get("SLURMD_NODENAME"), job=os.environ.get("SLURM_JOB_ID"),
                          temperature=branch["temperature"], kl_check_every=config["kl_check_every"])), flush=True)
    sys.argv = command
    trainer.train(trainer.parse())

    summary = read(output / "summary.json")
    end = summary["iterations"]
    assert start < end and summary["from_iteration"] == start
    assert summary["reason"] == ("target_iterations" if cli.smoke else "segment_time_budget")
    assert summary["config"] == config
    check_rounds(output, start, end, config["first_seed"], config["games"], config)
    future_seed = next_seed + (end - start) * config["games"]
    verify_state(torch.load(latest, map_location="cpu", weights_only=False), end, future_seed, config)
    checkpoint = output / f"snapshot-{end:03}.pt"
    if not checkpoint.exists():
        os.link(latest, checkpoint)
    assert checkpoint.samefile(latest)
    payload = dict(stage=cli.stage, iteration=end, run_from=start, next_seed=future_seed, checkpoint=str(checkpoint),
                   sha256=sha(checkpoint), input_sha256=input_sha, recipe_sha256=sha(recipe_path),
                   reason=summary["reason"], elapsed_seconds=summary["elapsed_seconds"], job=os.environ.get("SLURM_JOB_ID"))
    json_file(receipt_path, payload)
    if not cli.smoke and cli.stage == 3:
        json_file(root / "endpoint.json", payload)
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
