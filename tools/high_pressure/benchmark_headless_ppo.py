"""Time complete PPO batches on a disposable copy of the frozen start."""

import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
import time

import torch

from train_v13 import configure_execution, load_execution, read, restore, sha
from verify_curve_training import play


def tensor_digest(value):
    return sha256(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()


def state_digest(value):
    digest = sha256()

    def visit(item):
        if torch.is_tensor(item):
            digest.update(tensor_digest(item).encode())
        elif isinstance(item, dict):
            for key, entry in sorted(item.items()):
                digest.update(repr(key).encode())
                visit(entry)
        elif isinstance(item, (tuple, list)):
            for entry in item:
                visit(entry)
        else:
            digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()


def main(args):
    ctx = load_execution(args.work, args.release)
    assert ctx.main_model_only and ctx.guide is None
    entry = read(args.work / "resume-entry.json")
    checkpoint = args.work / "training/latest.pt"
    assert entry["iteration"] == ctx.parent["iteration"] == ctx.recipe["parent_iteration"]
    assert sha(checkpoint) == entry["checkpoint_sha256"]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    restore(ctx, saved)
    execution = configure_execution(ctx, args.execution)
    occupancy = Counter()
    if args.profile_occupancy:
        forward = ctx.trainer.model_output

        def count_rows(model, features, cards, legal, precision):
            if torch.is_inference_mode_enabled():
                occupancy[len(features)] += 1
            return forward(model, features, cards, legal, precision)

        ctx.trainer.model_output = count_rows
    rows = []
    history = list(saved["rollout_history"])
    for offset in range(args.rounds):
        torch.cuda.reset_peak_memory_stats()
        low = saved["next_game_seed"] + offset * ctx.games
        begin = time.perf_counter()
        cpu_start = time.process_time()
        batch, sampling = play(ctx, low, args.output.with_suffix(".failure.json"))
        returned = time.perf_counter()
        torch.cuda.synchronize()
        split = time.perf_counter()
        sampling_cpu = time.process_time() - cpu_start
        if args.profile_decisions:
            assert args.profile_update and args.rounds == 1
            batch = {k: v[:args.profile_decisions] for k, v in batch.items()}
        profile = (torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                     torch.profiler.ProfilerActivity.CUDA])
                   if args.profile_update else nullcontext())
        with profile:
            stats = ctx.trainer.update(ctx.model, None, ctx.optimizer, batch, ctx.arguments, saved["iteration"] + offset)
        torch.cuda.synchronize()
        if hasattr(ctx, "finish_rollout"):
            ctx.finish_rollout(sampling)
        end = time.perf_counter()
        assert sampling["terminal_events"] == ctx.games
        assert stats["updated_decisions"] == len(batch["actions"])
        assert stats["stop"] == "all_minibatches" and stats["before"]["log_ratio_rms"] < 1e-5, stats
        checkpoint_seconds = 0.0
        if args.checkpoint_io:
            iteration = saved["iteration"] + offset + 1
            history.append(dict(rollout_sha256=sampling["rollout_sha256"], optimizer_steps=stats["optimizer_steps"]))
            target = args.output.with_suffix(".scratch.pt")
            saving = time.perf_counter()
            ctx.trainer.save(target, dict(meta=ctx.config, iteration=iteration, rollout_history=history,
                                          model=ctx.model.state_dict(), optimizer=ctx.optimizer.state_dict(),
                                          torch_rng=torch.random.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                                          next_game_seed=low + ctx.games))
            ctx.trainer.snapshot_checkpoint(target, iteration, ctx.config["snapshot_every"])
            checkpoint_seconds = time.perf_counter() - saving
        result = dict(sampling=sampling, update=stats, sampling_seconds=split - begin,
                      sampling_cpu_seconds=sampling_cpu, sampling_sync_seconds=split - returned,
                      update_seconds=end - split, gpu_peak_bytes=torch.cuda.max_memory_allocated(),
                      checkpoint_seconds=checkpoint_seconds,
                      torch_rng=tensor_digest(torch.random.get_rng_state()),
                      cuda_rng=tensor_digest(torch.cuda.get_rng_state()), occupancy=dict(occupancy))
        occupancy.clear()
        rows.append(result)
        ctx.trainer.emit(dict(execution=args.execution, offset=offset, **result))
        if args.profile_update:
            events = list(profile.key_averages())
            ordered = sorted(events, key=lambda e: e.self_device_time_total, reverse=True)
            ctx.trainer.json_file(args.output.with_suffix(".profile.json"), dict(
                profiled_decisions=len(batch["actions"]),
                total_self_device_us=sum(e.self_device_time_total for e in events),
                kernels=[dict(name=e.key, calls=e.count, self_device_us=e.self_device_time_total,
                              self_cpu_us=e.self_cpu_time_total) for e in ordered[:30]],
            ))
        if hasattr(ctx, "release_rollout"):
            ctx.release_rollout(batch)
        del batch
    output = dict(execution=execution, iteration=saved["iteration"], checkpoint_sha256=entry["checkpoint_sha256"],
                  gpu=ctx.gpu.name, gpu_memory=ctx.gpu.total_memory, rounds=rows,
                  weight_digest=state_digest(ctx.model.state_dict()),
                  optimizer_digest=state_digest(ctx.optimizer.state_dict()))
    if args.checkpoint_io:
        scratch = torch.load(args.output.with_suffix(".scratch.pt"), map_location="cpu", weights_only=False)
        assert scratch["iteration"] == saved["iteration"] + args.rounds
        assert scratch["next_game_seed"] == saved["next_game_seed"] + args.rounds * ctx.games
        assert scratch["rollout_history"] == history
        restore(ctx, scratch)
        assert state_digest(ctx.model.state_dict()) == output["weight_digest"]
        assert state_digest(ctx.optimizer.state_dict()) == output["optimizer_digest"]
        assert tensor_digest(torch.random.get_rng_state()) == rows[-1]["torch_rng"]
        assert tensor_digest(torch.cuda.get_rng_state()) == rows[-1]["cuda_rng"]
        output["scratch_resume_verified"] = True
    if hasattr(ctx, "bucket_stats"):
        output["sampling_buckets"] = ctx.bucket_stats()
    assert sha(checkpoint) == entry["checkpoint_sha256"]
    ctx.trainer.json_file(args.output, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("work", "release", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("execution")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--profile-occupancy", action="store_true")
    parser.add_argument("--profile-update", action="store_true")
    parser.add_argument("--profile-decisions", type=int)
    parser.add_argument("--checkpoint-io", action="store_true",
                        help="Time normal atomic saves into a separate scratch checkpoint")
    main(parser.parse_args())
