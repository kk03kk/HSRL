"""Evaluate a candidate shard on the locked v6 HSRL Score arena."""

import argparse
import gzip
import importlib.util
import json
from pathlib import Path
import sys

import torch
import taverngym as tg
from taverngym._core import WarbandBank

from score import check_row, locked_assets, read, sha


def verify_runtime(arena, field):
    wheel = read(arena / "wheel.json")
    package = arena / "package/taverngym"
    assert Path(tg.__file__).resolve().parent == package.resolve()
    assert wheel["sha256"] == field["wheel_sha256"] == sha(wheel["wheel"])
    assert sha(package / "_core.abi3.so") == wheel["native_sha256"]
    assert tg.build_info()["source_hash"] == field["engine"]
    assert (tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS) in ((4127, 130, 335), (4131, 130, 335))


def runner(arena):
    spec = importlib.util.spec_from_file_location("frozen_eval", arena / "v4_evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("protocol", type=Path)
    ap.add_argument("arena", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("checkpoint_sha256")
    ap.add_argument("out", type=Path)
    ap.add_argument("index", type=int)
    ap.add_argument("--anchored-policy", action="store_true")
    a = ap.parse_args()
    protocol = read(a.protocol)
    field, e = protocol["arena"], protocol["evaluation"]
    verify_runtime(a.arena, field)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name().startswith("NVIDIA H100 NVL")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert sha(a.checkpoint) == a.checkpoint_sha256
    seeds, _, holdout = locked_assets(a.arena, protocol)
    assert sha(holdout["bank"]) == holdout["sha256"]
    size = e["shard_size"]
    assert 0 <= a.index < len(seeds) // size
    specs = seeds[a.index * size:(a.index + 1) * size]
    frozen = runner(a.arena)
    if a.anchored_policy:
        from anchored_checkpoint import load_policy

        model, (version, _) = load_policy(a.checkpoint, frozen)
    else:
        model, (version, _) = frozen.load_model(str(a.checkpoint.resolve()))
    bank = WarbandBank(holdout["bank"])
    rows = frozen.play(specs, model, bank, field["mode"])
    for row, spec in zip(rows, specs, strict=True):
        check_row(row, spec, holdout["anchors"])
    identity = dict(policy=e["policy"], precision=e["precision"], policy_batch_size=e["policy_batch_size"],
                    workers=e["workers"], checkpoint_sha256=a.checkpoint_sha256,
                    bank_sha256=holdout["sha256"], seed_manifest_sha256=e["seed_manifest_sha256"],
                    wheel_sha256=field["wheel_sha256"])
    a.out.mkdir(parents=True, exist_ok=True)
    output = a.out / f"{a.index:02}.json.gz"
    if output.exists():
        raise FileExistsError(output)
    temporary = output.with_suffix(".partial")
    with gzip.open(temporary, "wt", compresslevel=2) as stream:
        json.dump(dict(engine=field["engine"], device="cuda", iteration=version,
                       identity=identity, rows=rows), stream, separators=(",", ":"))
    temporary.replace(output)
    print(a.index, len(rows), flush=True)


if __name__ == "__main__":
    main()
