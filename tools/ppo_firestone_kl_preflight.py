"""Compare KL probe intervals on one identical Firestone PPO batch in memory."""

import argparse
from copy import deepcopy
from hashlib import file_digest
import importlib.util
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import taverngym as tg
from taverngym.bc_train import configure, json_file
from taverngym.warband import Fields
import torch


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def equal(left, right):
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    recipe = read(args.recipe)
    parent = args.project / recipe["parent"]
    endpoint = read(parent)
    checkpoint = Path(endpoint["checkpoint"])
    source = parent.parent / "ppo_train.frozen.py"
    assert sha(source) == recipe["trainer_sha256"]
    assert sha(checkpoint) == recipe["parent_sha256"] == endpoint["sha256"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    meta = state["meta"]
    assert state["iteration"] == recipe["parent_iteration"] == endpoint["iteration"]
    assert state["next_game_seed"] == endpoint["next_seed"]
    assert tg.build_info()["source_hash"] == meta["source"]
    assert str(torch.__version__) == meta["torch"]
    assert torch.cuda.device_count() == 1
    device = torch.cuda.get_device_properties(0)
    assert device.name == "NVIDIA H100 NVL" and device.total_memory >= 90 * 1024**3
    assert meta["branch"]["target_kl"] == recipe["target_kl"]
    assert meta["branch"]["rollback_kl"] == recipe["rollback_kl"]
    assert len(state["optimizer"]["state"]) == 127

    spec = importlib.util.spec_from_file_location("hsrl_frozen_ppo", source)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    trainer.UTILITY = tuple(meta["placement_utility"])
    configure(meta["seed"])
    torch.use_deterministic_algorithms(True)
    width = meta["policy_batch_size"]
    reference = trainer.make_model(state["model"], width).requires_grad_(False)
    torch.random.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    identity = meta["branch"]["arena_plan"]["seven"]
    arena = Fields(Path(identity["bank"]).with_name("arena.json"))
    assert arena.identity == meta["branch"]["arena_plan"]
    read_start = perf_counter()
    # This preflight uses a separate seed range and never publishes a training checkpoint.
    seed = 3722587461000000000
    batch, sample = trainer.sample(reference, seed, meta["games"], meta["concurrent"], meta["workers"],
                                   meta["precision"], args.output.with_name("sample-failure.json"),
                                   tuple(meta["fields"]), arena_factory=arena, temperature=recipe["temperature"])
    rollout_seconds = perf_counter() - read_start
    assert sample["terminal_events"] == meta["games"] == 256
    assert sample["fields"]["seven"]["warband"]["repeats"] == 0
    assert sample["fields"]["seven"]["warband"]["live_tail_turns"] == 0

    common = {k: meta[k] for k in ("seed", "resident_rollout", "defer_metrics", "microbatch", "precision", "lr_scale",
                                   "bc_kl_scale", "minibatch")}
    common.update(parent=True, temperature=recipe["temperature"], continuation_lr=meta["branch"]["continuation_lr"],
                  target_kl=recipe["target_kl"], rollback_kl=recipe["rollback_kl"], entropy_coef=meta["branch"]["entropy"])
    baseline = None
    diagnostics = []
    for frequency in (meta["kl_check_every"], recipe["kl_check_every"]):
        model = trainer.make_model(state["model"], width)
        optimizer = torch.optim.AdamW(model.parameters(), lr=common["continuation_lr"], weight_decay=0, fused=True)
        optimizer.load_state_dict(deepcopy(state["optimizer"]))
        torch.cuda.synchronize()
        start = perf_counter()
        info = trainer.update(model, reference, optimizer, batch, SimpleNamespace(**common, kl_check_every=frequency),
                              state["iteration"])
        torch.cuda.synchronize()
        update_seconds = perf_counter() - start
        updated = (model.state_dict(), optimizer.state_dict())
        if baseline is None:
            baseline = updated
        else:
            assert equal(baseline, updated), "KL probe frequency changed the trained tensors or optimizer"
        diagnostics.append(dict(frequency=frequency, update_seconds=update_seconds, **info))
    assert diagnostics[0]["optimizer_steps"] == diagnostics[1]["optimizer_steps"]
    assert diagnostics[0]["updated_decisions"] == diagnostics[1]["updated_decisions"] == sample["decisions"]
    assert diagnostics[0]["stop"] == diagnostics[1]["stop"] == "all_minibatches"
    receipt = dict(identical=True, parent=recipe["parent_sha256"], recipe_sha256=sha(args.recipe),
                   node=os.environ.get("SLURMD_NODENAME"), job=os.environ.get("SLURM_JOB_ID"), device=device.name,
                   device_bytes=device.total_memory, temperature=recipe["temperature"], rollout_seconds=rollout_seconds,
                   sampling=sample, runs=diagnostics, checkpoints_published=0)
    json_file(args.output, receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
