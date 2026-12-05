"""Compare the continuous head's eager and graphed PPO sampling and replay."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
import taverngym as tg

from smooth_economy_boundary import SmoothEconomyBoundary
from unified_economy import load_head
from v13_performance import enable_head_graph


def read(path):
    return json.loads(path.read_bytes())


def main(args):
    audits = args.audits
    stage = audits / "37.2-v2.0-from4084-20261205/stage-01"
    previous = stage.with_name("stage-02") if args.compact_compare else audits / "37.2-v2.0-ppo-2h-20261204"
    night = audits / "37.2-firestone-night-20261203"
    sys.path[:0] = [str(stage), str(audits / "37.2-firestone-v5-20261203")]
    from ppo_firestone_night import frozen_trainer
    from train_v13 import FocalFields

    assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name()
    assert tg.build_info()["source_hash"] == "12fa9cbb4e90ee40"
    endpoint = read(previous / "endpoint.json")
    policy = previous / "final-policy.pt"
    with policy.open("rb") as stream:
        assert endpoint["policy_sha256"] == file_digest(stream, "sha256").hexdigest()
    bundle = torch.load(policy, map_location="cpu", weights_only=True)
    fields = FocalFields(stage / "train-arena.json")
    config = endpoint["config"]
    assert fields.identity["seven"]["bank_sha256"] == config["branch"]["arena_plan"]["seven"]["bank_sha256"]
    restored = None
    if args.compact_compare:
        checkpoint = previous / "training/latest.pt"
        with checkpoint.open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == endpoint["checkpoint_sha256"]
        restored = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert restored["iteration"] == bundle["iteration"]
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    result = {}
    modes = ("smooth-graph", "compact-graph") if args.compact_compare else ("hard-graph", "smooth-eager", "smooth-graph")
    reference_update = None
    for mode in modes:
        trainer = frozen_trainer(night / "ppo_train.frozen.py", read(night / "37.2-firestone-night.json"),
                                 read(audits / "37.2-reward-mainline-20261202/mean/inheritance.json"))
        trainer.UTILITY = tuple(config["placement_utility"])
        trainer.configure(config["seed"])
        argspec = SimpleNamespace(**{k: config[k] for k in ("seed", "minibatch", "microbatch", "precision",
                        "lr_scale", "bc_kl_scale", "kl_check_every", "resident_rollout", "defer_metrics")},
                     **{k: config["branch"][k] for k in ("temperature", "continuation_lr", "target_kl", "rollback_kl")},
                     entropy_coef=config["branch"]["entropy"], parent=True)
        model = trainer.make_model(bundle["model"], config["policy_batch_size"])
        guide = load_head(model, bundle["policy"])
        if mode != "hard-graph":
            guide = SmoothEconomyBoundary(guide, 2, compact=True) if mode == "compact-graph" else SmoothEconomyBoundary(guide, 2)
        base = trainer.model_output

        def forward(net, x, c, legal, precision):
            return guide.apply(base(net, x, c, legal, precision), x, c, legal)

        trainer.model_output = forward
        if mode.endswith("-graph"):
            enable_head_graph(SimpleNamespace(guide=guide, model=model, arguments=argspec, config=config))
        def sample(seed, count):
            return trainer.sample(model, seed, count, min(count,config["concurrent"]), config["workers"], "bf16",
                                  args.output.with_name(f"error-{mode}.json"), ("seven",),
                                  arena_factory=fields, temperature=argspec.temperature)
        sample(3722587498000080000, 64)
        trainer.configure(config["seed"] + 1)
        start = time.monotonic()
        batch, metrics = sample(3722587498000090000, 256)
        elapsed = time.monotonic()-start
        assert metrics["terminal_events"] == 256
        tensor_batch = {k: torch.from_numpy(v).cuda() for k,v in batch.items()}
        tensor_batch["mask"] = tensor_batch["mask"].bool()
        selected = torch.arange(len(batch["actions"]),device="cuda")
        replay = trainer.policy_kl(model,tensor_batch,selected,argspec.microbatch,argspec.precision,
                                   temperature=argspec.temperature)
        assert replay["log_ratio_rms"] < 1e-5 and replay["max_abs_log_ratio"] < 5e-4
        result[mode] = dict(decisions=metrics["decisions"], seconds=elapsed, decisions_sec=metrics["decisions"]/elapsed,
                            rollout_sha256=metrics["rollout_sha256"], replay=replay)
        if mode == "smooth-graph" and not args.compact_compare:
            assert result["smooth-eager"]["rollout_sha256"] == metrics["rollout_sha256"]
        if mode == "compact-graph":
            assert result["smooth-graph"]["rollout_sha256"] == metrics["rollout_sha256"]
        if mode in ("smooth-graph", "compact-graph"):
            optimizer = torch.optim.AdamW(model.parameters(), lr=argspec.continuation_lr, weight_decay=0,fused=True)
            if restored is not None:
                optimizer.load_state_dict(restored["optimizer"])
            before_update = time.monotonic()
            update = trainer.update(model, None, optimizer, batch, argspec, bundle["iteration"])
            result[mode]["disposable_batch_update"] = update
            result[mode]["disposable_update_seconds"] = time.monotonic() - before_update
            if args.compact_compare:
                weights = {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}
                if reference_update is None:
                    reference_update = weights
                else:
                    assert all(torch.equal(reference_update[k], value) for k, value in weights.items())
                    result[mode]["updated_weights_exact"] = True
        del trainer, base, model, guide, batch, tensor_batch
        torch.cuda.empty_cache()
    result["gpu"] = torch.cuda.get_device_name()
    result["iteration"] = bundle["iteration"]
    with args.output.open("x", encoding="utf8") as stream:
        stream.write(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audits",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--compact-compare", action="store_true")
    main(parser.parse_args())
