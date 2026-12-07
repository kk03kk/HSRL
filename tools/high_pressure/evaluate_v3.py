"""Score one 30-game shard of the sealed V3.0 reference panel on CPU BF16."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import taverngym as tg
from taverngym._core import BcArena, WarbandBank
from taverngym.entity_policy import EntityPolicy


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def terminal_board(arena, index, row):
    player = json.loads(arena.state_json(index))["players"][row["seat"]]
    board = player["last_board"]
    frame = row["rounds"][-1] if row["rounds"] else None
    return dict(hero=player["hero"], agrees_with_last_end=bool(
        frame and frame["attack"] == sum(m["atk"] for m in board)
        and frame["health"] == sum(m["hp"] for m in board)),
        board=[{k: m[k] for k in ("card", "races", "kw", "bonus_kw", "shield_hits", "atk", "hp")}
               for m in board])


@torch.inference_mode()
def evaluate(args):
    root = args.project.resolve()
    release = read(root / "deploy/37.2-v3.0.json")
    field = release["arena"]
    panel = release["evaluation"]
    work = root / release["artifacts"]
    runtime = root / field["runtime"]
    native = Path(tg.build_info()["file"]).resolve()
    if (digest(native) != field["native_sha256"]
            or tg.build_info()["source_hash"] != field["engine"]
            or not tg.build_is_current(runtime / "source")
            or hashlib.sha256(tg.hsrl_config_json().encode()).hexdigest() != field["rules_sha256"]):
        raise ValueError("Load the registered Linux wheel and engine rules")
    bank_path = work / field["holdout"]
    seed_file = work / panel["seeds"]
    if digest(bank_path) != field["holdout_bank_sha256"] or digest(seed_file) != panel["seeds_sha256"]:
        raise ValueError("Bank or seed panel differs from the baseline")
    size = panel["shard_size"]
    seeds = read(seed_file)[args.index * size:(args.index + 1) * size]
    if args.index < 0 or len(seeds) != size:
        raise ValueError("Shard index outside the panel")

    policy = args.policy or root / release["policy"]["path"]
    policy_hash = digest(policy)
    if args.policy is None and policy_hash != release["policy"]["sha256"]:
        raise ValueError("Baseline weight digest differs")
    args.output.mkdir(parents=True, exist_ok=True)
    dest = args.output / f"candidate-{args.index}.json.gz"
    if dest.exists():
        raise FileExistsError(dest)
    model = EntityPolicy().eval()
    model.load_state_dict(torch.load(policy, map_location="cpu", weights_only=True)["model"])
    torch.set_num_threads(8)
    arena = BcArena.with_warbands(seeds, True, 8, WarbandBank(str(bank_path)), 7, 1, 0, field["mode"])
    while True:
        slots, features, cards, mask = arena.observe()
        n = len(slots) // 4
        if n == 0:
            break
        arrays = [np.frombuffer(v, dtype).reshape(n, -1)
                  for v, dtype in [(features, "<f4"), (cards, "<i4"), (mask, "u1")]]
        legal = arrays[-1]
        active = legal.sum(1) > 1
        actions = legal.argmax(1)
        if active.any():
            tensors = [torch.from_numpy(v[active]) for v in arrays]
            with torch.autocast("cpu", dtype=torch.bfloat16):
                actions[active] = model(*tensors).logits.float().argmax(1).numpy()
        if not legal[np.arange(n), actions].all():
            raise RuntimeError("Invalid action")
        arena.step(actions.tolist())
    rows = json.loads(arena.results())
    if [r["seed"] for r in rows] != seeds or any(r["seat"] != r["seed"] % 8 for r in rows):
        raise RuntimeError("Panel identity differs")
    if args.capture_boards:
        for index, row in enumerate(rows):
            row["terminal"] = terminal_board(arena, index, row)
    payload = dict(policy_sha256=policy_hash, engine=field["engine"], bank=field["holdout_bank_sha256"],
                   seed_manifest=panel["seeds_sha256"], precision=panel["inference"], rows=rows)
    # Link a completed private temp file so concurrent submissions cannot overwrite a shard.
    import os
    import tempfile
    with tempfile.NamedTemporaryFile(dir=args.output, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with gzip.open(partial, "wt", encoding="utf8") as stream:
            json.dump(payload, stream, separators=(",", ":"))
        os.link(partial, dest)
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--policy", type=Path, help="Candidate main-model policy, defaults to 8941")
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-boards", action="store_true", help="Record the final recruit board for route analysis")
    evaluate(parser.parse_args())
