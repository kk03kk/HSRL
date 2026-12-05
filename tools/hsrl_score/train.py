"""Migrate the frozen V1.1 PPO state to the official reward and v6 training field."""

import argparse
from copy import deepcopy
from math import floor, isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
import taverngym as tg
from taverngym._core import BcArena
from taverngym.bc_train import save
from taverngym.warband import Fields

from evaluate import verify_runtime
from rollout_retry import sample_with_turn_limit_replacement, spare_seed_range
from score import locked_assets, publish, read, rewards, sha


GPU = "NVIDIA H100 NVL"
ENDPOINT_RESERVE_SECONDS = 60


def segment_seconds(requested, deadline, now):
    """Apply the scheduler cutoff after all wrapper-side initialization."""
    if deadline is None:
        return requested
    remaining = floor(deadline - now) - ENDPOINT_RESERVE_SECONDS
    if remaining <= 0:
        raise ValueError("Insufficient scheduler time to start PPO and publish its endpoint")
    return min(requested, remaining) if requested is not None else remaining


class FocalFields(Fields):
    """Use natural model placements as the terminal event for PPO only."""

    def __call__(self, seeds, name, workers):
        spec = self.spec[name]
        assert spec["mode"] == "board-replay-t1" and spec["seats"] == 7
        return BcArena.with_warbands(
            seeds, spec["mixed"], workers, self.banks[spec["bank"]][0],
            spec["seats"], spec["start"], spec["level"], spec["mode"],
            stop_at_focal_placement=True,
        )


def value_mse(batch):
    return float(np.mean(np.square(batch["returns"] - batch["old_value"])))


def arguments(release, output, arena, parity, config, stop_after, seconds, *, gpu=GPU):
    branch = config["branch"]
    flags = ["ppo_train", "train", "--resume", "--out", str(output), "--resident-rollout",
             "--init", str(release / "parents/BC.pt"), "--admission", str(release / "parents/admission.json"),
             "--parent", str(release / "parents/B312-R2.pt"), "--parent-sha256", branch["parent_sha256"],
             "--parent-engine", branch["parent_engine"], "--parent-parity", str(parity),
             "--code-commit", config["code_commit"],
             "--arena-plan", str(arena), "--expected-gpu", gpu, "--stop-after", str(stop_after)]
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


def same_state(a, b):
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_state(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same_state(x, y) for x, y in zip(a, b))
    return a == b


def prepare(a, trainer, protocol, config, parent, fields, origin, output, sample_games):
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    assert not latest.exists(), f"Prepared training directory already exists: {latest}"
    if a.device == "cuda":
        model = trainer.make_model(parent["model"], config["policy_batch_size"])
    else:
        model = trainer.EntityPolicy(**trainer.MODEL).eval()
        model.load_state_dict(parent["model"], strict=True)
        trainer.inputs = lambda *arrays: tuple(torch.from_numpy(np.ascontiguousarray(x)) for x in arrays)

        def cpu_output(net, features, cards, mask, precision):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=precision == "bf16"):
                return net(features, cards, mask)

        trainer.model_output = cpu_output
    adamw = torch.optim.AdamW(model.parameters(), lr=config["branch"]["continuation_lr"],
                             weight_decay=0, fused=True)
    adamw.load_state_dict(parent["optimizer"])
    assert same_state(parent["model"], {k: v.cpu() for k, v in model.state_dict().items()})
    loaded = adamw.state_dict()
    assert loaded["param_groups"] == parent["optimizer"]["param_groups"]
    for key, values in loaded["state"].items():
        assert same_state({k: v.cpu() if torch.is_tensor(v) else v for k, v in values.items()},
                          parent["optimizer"]["state"][key])
    torch.random.set_rng_state(parent["torch_rng"])
    assert torch.equal(torch.random.get_rng_state(), parent["torch_rng"])
    if a.device == "cuda":
        torch.cuda.set_rng_state(parent["cuda_rng"])
        assert torch.equal(torch.cuda.get_rng_state(), parent["cuda_rng"])

    seed = protocol["decision_review"]["validation_seed_end"] + 10_000
    for rank, reward in enumerate(rewards(protocol), 1):
        adv, target = trainer.gae(np.zeros(3, dtype=np.float32), reward, 1.0, .995)
        assert np.isclose(target[-1], reward) and np.isfinite(adv).all(), rank
    new = trainer.UTILITY
    old = tuple(parent["meta"]["placement_utility"])
    generator_seed = 37201880
    batch, stats = trainer.sample(
        model, seed, sample_games, sample_games, config["workers"], config["precision"],
        output / "preflight-failure.json", tuple(fields.spec), arena_factory=fields,
        generator=torch.Generator(device=a.device).manual_seed(generator_seed),
        temperature=config["branch"]["temperature"],
    )
    trainer.UTILITY = old
    reference, prior_stats = trainer.sample(
        model, seed, sample_games, sample_games, config["workers"], config["precision"],
        output / "reference-failure.json", tuple(fields.spec), arena_factory=fields,
        generator=torch.Generator(device=a.device).manual_seed(generator_seed),
        temperature=config["branch"]["temperature"],
    )
    trainer.UTILITY = new
    assert stats["terminal_events"] == prior_stats["terminal_events"] == sample_games
    for key in ("features", "cards", "mask", "actions", "old_logp", "old_value", "placement"):
        assert np.array_equal(batch[key], reference[key]), key
    assert np.isfinite(batch["returns"]).all() and np.isfinite(batch["advantage"]).all()
    assert not np.array_equal(batch["returns"], reference["returns"])
    assert np.isclose(stats["fields"]["seven"]["utility"], stats["reward_sum"] / sample_games)
    probability_replay = None
    if a.device == "cuda" and a.temperature is not None:
        indexes = np.random.default_rng(generator_seed).choice(len(batch["actions"]), 4096, replace=False)
        kw = dict(microbatch=config["microbatch"], precision=config["precision"])
        correct = trainer.policy_kl(model, batch, indexes, temperature=a.temperature, **kw)
        wrong = trainer.policy_kl(model, batch, indexes, temperature=1.0, **kw)
        assert correct["log_ratio_rms"] < .003 and correct["max_abs_log_ratio"] < .03, correct
        if a.temperature != 1.0:
            assert wrong["log_ratio_rms"] > correct["log_ratio_rms"] + .01, wrong
        probability_replay = dict(same_temperature=correct, wrong_temperature=wrong, decisions=len(indexes))

    # Save the original weights, optimizer and RNG bytes. The diagnostic samples
    # do not advance the preserved next training seed or either saved RNG.
    migrated = dict(parent, meta=config)
    save(latest, migrated)
    loaded = torch.load(latest, map_location="cpu", weights_only=False)
    assert loaded["meta"] == config
    for key in parent.keys() - {"meta"}:
        assert same_state(loaded[key], parent[key]), key
    publish(output / "preflight.json", dict(
        protocol_sha256=sha(a.protocol), checkpoint_sha256=sha(latest),
        parent_sha256=origin["sha256"], engine=config["source"],
        arena_bank_sha256=fields.identity["seven"]["bank_sha256"], iteration=origin["iteration"],
        next_seed=origin["next_seed"], model_tensors_verified=len(parent["model"]),
        optimizer_states_verified=len(parent["optimizer"]["state"]), rng_verified=True,
        stop_at_focal_placement=isinstance(fields, FocalFields),
        validation_device=a.device, cuda_rng_restored_to_device=a.device == "cuda",
        cuda_total_memory_bytes=(torch.cuda.get_device_properties(0).total_memory if a.device == "cuda" else None),
        placement_reward=list(new), old_placement_reward=list(old), smoke_games=sample_games,
        smoke_seed=seed, smoke_mean_score=stats["reward_sum"] / sample_games,
        same_sampled_actions=True, old_target_mse=value_mse(reference), new_target_mse=value_mse(batch),
        temperature=config["branch"]["temperature"], probability_replay=probability_replay,
        optimizer_updates_executed=0, checkpoint=str(latest),
    ))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("prepare", "verify-resume", "resume"))
    ap.add_argument("protocol", type=Path)
    ap.add_argument("arena", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--stop-after", type=int)
    ap.add_argument("--seconds", type=int)
    ap.add_argument("--deadline-unix-seconds", type=int, help="Absolute scheduler cutoff for resume")
    ap.add_argument("--legacy-parity", type=Path)
    ap.add_argument("--training-runtime", type=Path, help="Qualified PPO-only native runtime with focal termination")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--temperature", type=float, help="Explicit fixed rollout and PPO temperature for an isolated branch")
    ap.add_argument("--economy-audit", action="store_true", help="Log action counts from the actual PPO rollout batch")
    ap.add_argument("--replace-turn-limit", action="store_true", help="Replace T100-capped PPO rollout games")
    ap.add_argument("--experiment", type=Path, help="Pin an isolated continuation seed range and pressure arm")
    ap.add_argument("--diagnostic-mig", action="store_true", help="Allow the zero-update resume check on H100 MIG")
    a = ap.parse_args()
    if a.diagnostic_mig and a.stage != "verify-resume":
        ap.error("--diagnostic-mig is limited to verify-resume without optimizer updates")
    if a.seconds is not None and a.seconds <= 0:
        ap.error("--seconds must be positive")
    if a.deadline_unix_seconds is not None and a.stage != "resume":
        ap.error("--deadline-unix-seconds only applies to resume")
    protocol = read(a.protocol)
    arena, output = a.arena.resolve(), a.output.resolve()
    audits = arena.parent
    night = audits / "37.2-firestone-night-20261203"
    release = audits / "37.2-official-258741-SgCc8Jbh"
    # Import the historical compatibility wrapper from the frozen v5 audit.
    sys.path.insert(0, str(audits / "37.2-firestone-v5-20261203"))
    from ppo_firestone_night import check_rounds, frozen_trainer, verify_state

    runtime = a.training_runtime.resolve() if a.training_runtime else arena
    engine_contract = dict(protocol["arena"])
    if a.training_runtime:
        qualification = read(runtime / "focal-parity.json")
        assert qualification["v6_engine"] == protocol["arena"]["engine"]
        assert qualification["focal_trajectory_identical"] and qualification["full_lobby_identical"]
        assert qualification["v6_train_bank_sha256"] == protocol["arena"]["train_bank_sha256"]
        engine_contract.update(engine=qualification["engine"], wheel_sha256=qualification["wheel_sha256"])
    verify_runtime(runtime, engine_contract)
    if a.device == "cuda":
        assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name().startswith(GPU)
    if a.stage != "prepare":
        assert a.device == "cuda"
    runtime_gpu = torch.cuda.get_device_name() if a.device == "cuda" else None
    if a.stage == "resume" or (runtime_gpu is not None and a.temperature is not None and not a.diagnostic_mig):
        assert runtime_gpu == GPU and torch.cuda.get_device_properties(0).total_memory >= 90 * 1024**3, (
            f"This recipe requires one full H100 NVL, found {runtime_gpu}"
        )
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    origin = read(night / "endpoint.json")
    assert sha(origin["checkpoint"]) == origin["sha256"] == protocol["baseline"]["checkpoint_sha256"]
    assert origin["iteration"] == protocol["baseline"]["iteration"]
    state = torch.load(origin["checkpoint"], map_location="cpu", weights_only=False)
    original = state["meta"]
    verify_state(state, origin["iteration"], origin["next_seed"], original)
    trainer = frozen_trainer(night / "ppo_train.frozen.py", read(night / "37.2-firestone-night.json"),
                             read(audits / "37.2-reward-mainline-20261202/mean/inheritance.json"))
    assert original["model"] == trainer.MODEL and original["recipe"] == trainer.RECIPE
    assert tuple(original["placement_utility"]) == trainer.UTILITY and original["torch"] == str(torch.__version__)
    trainer.UTILITY = rewards(protocol)
    eval_seeds, train_bank, _ = locked_assets(arena, protocol)
    arena_plan = arena / "banks/train-arena.json"
    fields = (FocalFields if a.training_runtime else Fields)(arena_plan)
    assert fields.identity["seven"]["bank_sha256"] == train_bank["sha256"]
    assert sha(train_bank["bank"]) == train_bank["sha256"]
    config = deepcopy(original)
    config.update(source=engine_contract["engine"], code_commit=read_source_commit(runtime),
                  placement_utility=list(trainer.UTILITY))
    config["branch"]["arena_plan"] = fields.identity
    if a.temperature is not None:
        assert isfinite(a.temperature) and a.temperature > 0
        config["branch"]["temperature"] = a.temperature
    experiment = read(a.experiment) if a.experiment else None
    pressure_fields = None
    if experiment:
        assert a.training_runtime and a.stage != "prepare" and a.replace_turn_limit == (a.stage == "resume")
        config["first_seed"] = experiment["first_seed"]
        pressure_path = Path(experiment["pressure_arena"])
        pressure_fields = FocalFields(pressure_path)
        pressure = pressure_fields.identity["seven"]
        assert pressure["bank_sha256"] == experiment["pressure_sha256"]
        assert 2 <= experiment["pressure_every"] <= 16
    first_seed = config["first_seed"]
    end_seed = first_seed + config["iterations"] * config["games"]
    assert not any(first_seed <= row["seed"] < end_seed for row in eval_seeds), "Training and evaluation seeds overlap"
    if a.replace_turn_limit:
        assert a.stage == "resume" and tuple(fields.spec) == ("seven",)
        spare_start, spare_end = spare_seed_range(first_seed, end_seed)
        assert not any(spare_start <= row["seed"] < spare_end for row in eval_seeds)
        assert spare_start > protocol["decision_review"]["validation_seed_end"] + 10_032
    if a.stage == "prepare":
        assert a.stop_after is None and a.seconds is None
        prepare(a, trainer, protocol, config, state, fields, origin, output, 32 if a.device == "cuda" else 8)
        return
    receipt = read(output / "preflight.json")
    assert receipt["protocol_sha256"] == sha(a.protocol) and receipt["engine"] == config["source"]
    assert receipt.get("stop_at_focal_placement", False) == bool(a.training_runtime)
    if a.temperature is not None:
        assert receipt["temperature"] == a.temperature and receipt["probability_replay"]
    latest = output / "latest.pt"
    if experiment and not latest.exists():
        assert a.stage == "verify-resume"
        parent_checkpoint = experiment["parent"]
        assert sha(parent_checkpoint) == experiment["parent_sha256"]
        parent = torch.load(parent_checkpoint, map_location="cpu", weights_only=False)
        old_config = deepcopy(config)
        old_config["first_seed"] = parent["meta"]["first_seed"]
        verify_state(parent, experiment["parent_iteration"], experiment["parent_next_seed"], old_config)
        assert first_seed >= old_config["first_seed"] + old_config["iterations"] * config["games"]
        parent["meta"] = config
        parent["next_game_seed"] = first_seed + parent["iteration"] * config["games"]
        save(latest, parent)
        publish(output / "experiment-start.json", dict(parent_sha256=experiment["parent_sha256"],
                iteration=parent["iteration"], next_seed=parent["next_game_seed"],
                checkpoint_sha256=sha(latest), experiment_sha256=sha(a.experiment)))
        del parent
    if experiment:
        start_receipt = read(output / "experiment-start.json")
        assert start_receipt["experiment_sha256"] == sha(a.experiment)
    state = torch.load(latest, map_location="cpu", weights_only=False)
    start, seed = state["iteration"], state["next_game_seed"]
    verify_state(state, start, seed, config)
    if start == origin["iteration"]:
        assert sha(latest) == receipt["checkpoint_sha256"]
    assert a.legacy_parity is not None
    parity = read(a.legacy_parity)
    assert parity["identical_trajectory"] is True and parity["engine"] == config["source"]
    assert parity["previous_engine"] == config["branch"]["parent_engine"]
    if a.stage == "verify-resume":
        assert a.stop_after is None and a.seconds is None

        class VerifiedBeforeSampling(Exception):
            pass

        def stop_before_sampling(model, first, *args, **kwargs):
            assert first == seed and tuple(model.state_dict()) == tuple(parent_keys)
            assert kwargs["temperature"] == config["branch"]["temperature"]
            raise VerifiedBeforeSampling

        parent_keys = list(state["model"])
        runtime_gpu = torch.cuda.get_device_name()
        trainer.sample = stop_before_sampling
        with TemporaryDirectory(dir=output) as scratch:
            dry_run = Path(scratch)
            # A diagnostic may use a partition of the same accelerator. Only its
            # private copy receives that device label. Production keeps the full card contract.
            test_config = dict(config, gpu=[runtime_gpu])
            save(dry_run / "latest.pt", dict(state, meta=test_config))
            del state
            sys.argv = arguments(release, dry_run, arena_plan, a.legacy_parity, test_config,
                                 start + 1, None, gpu=runtime_gpu)
            try:
                trainer.train(trainer.parse())
            except VerifiedBeforeSampling:
                tag = "resume-entry.json" if runtime_gpu == GPU else "resume-entry-mig.json"
                publish(output / tag, dict(engine=config["source"], iteration=start,
                        next_seed=seed, gpu=runtime_gpu, stopped_before_sampling=True,
                        cuda_total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                        temperature=config["branch"]["temperature"],
                        diagnostic_checkpoint_only=True, optimizer_updates_executed=0))
                return
        raise RuntimeError("Frozen trainer did not reach its sampling entry")
    assert a.stop_after is not None and start < a.stop_after <= config["iterations"]
    del state
    coaching = experiment.get("coach") if experiment else None
    coach_weight = 0.0
    if coaching:
        from economic_coach import apply_guidance, load_guidance

        floor_weight = coaching.get("floor_weight", 0.0)
        pair_weight = coaching.get("pair_weight", 1.0)
        assert 0.0 <= floor_weight <= coaching["initial_weight"] <= 1.0 and coaching["rounds"] > 0
        assert 0.0 < pair_weight <= 1.0
        coach = load_guidance(coaching)
        forward = trainer.model_output

        def advised_output(model, features, cards, legal, precision):
            out = forward(model, features, cards, legal, precision)
            return apply_guidance(coach, out, features, cards, legal, coach_weight, pair_weight)

        trainer.model_output = advised_output
    if a.economy_audit or a.replace_turn_limit or a.training_runtime:
        if a.economy_audit:
            from economy_metrics import rollout_economy
        sample = trainer.sample

        def capture_rng():
            return torch.random.get_rng_state(), torch.cuda.get_rng_state()

        def restore_rng(rng):
            cpu, cuda = rng
            torch.random.set_rng_state(cpu)
            torch.cuda.set_rng_state(cuda)

        def audited_sample(model, first, games, concurrent, workers, precision, failure, field_names, *,
                           arena_factory, temperature):
            nonlocal coach_weight
            assert temperature == config["branch"]["temperature"]
            offset = (first - first_seed) // games
            if experiment:
                offset -= experiment["parent_iteration"]
            use_pressure = experiment and offset % experiment["pressure_every"] == experiment["pressure_every"] - 1
            if coaching:
                decay = max(0.0, 1.0 - offset / coaching["rounds"])
                coach_weight = floor_weight + (coaching["initial_weight"] - floor_weight) * decay
            active_fields = pressure_fields if use_pressure else fields

            def collect(seed_groups=None, attempt=0):
                path = failure if attempt == 0 else failure.with_stem(f"{failure.stem}-retry-{attempt}")
                return sample(model, first, games, concurrent, workers, precision, path, field_names,
                              seed_groups=seed_groups, arena_factory=active_fields if a.training_runtime else arena_factory,
                              temperature=temperature)

            if a.replace_turn_limit:
                batch, stats = sample_with_turn_limit_replacement(
                    collect, first, games, first_seed, spare_start, capture_rng, restore_rng,
                )
            else:
                batch, stats = collect()
            if a.economy_audit:
                stats["economy"] = rollout_economy(batch, model)
            if a.training_runtime:
                stats["stop_at_focal_placement"] = True
            if experiment:
                stats["pressure_arm"] = "high" if use_pressure else "v6"
            if coaching:
                stats["coach_weight"] = coach_weight
            return batch, stats

        trainer.sample = audited_sample
    seconds = segment_seconds(a.seconds, a.deadline_unix_seconds, time.time())
    print(f"PPO effective time budget at trainer entry: {seconds}", flush=True)
    sys.argv = arguments(release, output, arena_plan, a.legacy_parity, config, a.stop_after, seconds, gpu=runtime_gpu)
    trainer.train(trainer.parse())
    end = read(output / "summary.json")["iterations"]
    assert end > start
    check_rounds(output, start, end, config["first_seed"], config["games"], config)


def read_source_commit(arena):
    return (arena / "source-commit.txt").read_text().strip()


if __name__ == "__main__":
    main()
