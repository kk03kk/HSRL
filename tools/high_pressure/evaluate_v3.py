"""Score a registered V3 reference shard on CPU BF16."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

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


def finish_panel(output, contract, seed_file, cards, policy_hash, iteration, project):
    """Publish the report as a directory only after the last complete shard is visible."""
    evaluation = read(contract)["evaluation"]
    count, remainder = divmod(evaluation["games"], evaluation["shard_size"])
    if remainder:
        raise ValueError("Incomplete last shard in registered panel")
    if any(not (output / f"candidate-{i}.json.gz").is_file() for i in range(count)):
        return
    destination = output / "final-comps"

    def published():
        path = destination / "summary.json"
        if not path.is_file():
            return False
        result = read(path)
        return (result["policy_sha256"] == policy_hash
                and result["seed_manifest"] == evaluation["seeds_sha256"]
                and (destination / "report.md").is_file() and (destination / "boards.jsonl.gz").is_file())

    if published():
        return
    locations = (Path(__file__).with_name("final_comp_report.py"),
                 Path(__file__).resolve().parent.parent / "hsrl_score/final_comp_report.py",
                 project / "tools/hsrl_score/final_comp_report.py")
    reporter = next((p for p in locations if p.is_file()), None)
    if reporter is None:
        raise FileNotFoundError("Include final_comp_report.py and hsreplay_s15_comps.json in the evaluation bundle")
    with tempfile.TemporaryDirectory(dir=output) as staging:
        ready = Path(staging) / "final-comps"
        args = [sys.executable,str(reporter),"--panel",str(output),"--contract",str(contract),
                "--seeds",str(seed_file),"--cards",str(cards),"--policy-sha256",policy_hash,"--output",str(ready)]
        if iteration is not None:
            args.extend(["--iteration",str(iteration)])
        subprocess.run(args,check=True)
        try:
            ready.rename(destination)
        except OSError:
            if not published():
                raise


@torch.inference_mode()
def evaluate(args):
    root = args.project.resolve()
    release_path = getattr(args, "release", None)
    if release_path is None:
        active = root / "deploy/37.2-active.json"
        release_path = read(active)["simulation_release"] if active.exists() else "deploy/37.2-v3.0.json"
    release = read(root / release_path)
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
    bundle = torch.load(policy, map_location="cpu", weights_only=True)
    iteration = bundle.get("iteration")
    report_args = (args.output, root / release_path, seed_file,
                   runtime / "source/crates/taverngym/data/cards-37.2.json", policy_hash, iteration, root)
    if dest.exists():
        if not (args.output / "final-comps").exists() and all(
                (args.output / f"candidate-{i}.json.gz").is_file() for i in range(panel["games"] // size)):
            # A failed reporting step can be retried from the immutable validated shards.
            finish_panel(*report_args)
            return
        raise FileExistsError(dest)
    model = EntityPolicy().eval()
    model.load_state_dict(bundle["model"])
    del bundle
    torch.set_num_threads(8)
    lobby = {"fixed_lobby":panel["fixed_lobby"]} if "fixed_lobby" in panel else {}
    from lobby_course import mask as draw_mask, registered_size, verify_rows
    course_size = registered_size(release)
    if course_size is not None:
        lobby = {"lobby_masks": [draw_mask(seed, course_size) for seed in seeds]}
    arena = BcArena.with_warbands(seeds, True, 8, WarbandBank(str(bank_path)), 7, 1, 0, field["mode"], **lobby)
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
    if course_size is not None:
        verify_rows(rows, size=course_size)
    if "score_definition" in panel:
        weights = panel["score_weights"]
        if len(weights) != 8 or any(not 1 <= row["rank"] <= 8 for row in rows):
            raise ValueError("Invalid placement reward contract")
        for row in rows:
            row["placement_reward"] = weights[row["rank"] - 1]
    for index, row in enumerate(rows):
        row["terminal"] = terminal_board(arena, index, row)
    payload = dict(policy_sha256=policy_hash, engine=field["engine"], bank=field["holdout_bank_sha256"],
                   seed_manifest=panel["seeds_sha256"], precision=panel["inference"], rows=rows)
    if field.get("top_four_rank_lock"):
        from check_top_four import check_top_four

        manifest = bank_path.parent / "manifest.json"
        if digest(manifest) != field["pool_manifest_sha256"]:
            raise ValueError("Warband provenance differs from the registered manifest")
        turns = read(manifest)["splits"]["holdout"]["turns"]
        sources = {(int(t), row["seed"]): row for t, v in turns.items() for row in v["provenance"]}
        payload["top_four"] = check_top_four(rows, sources, calibrated="reference_power" in field)
    # Link a completed private temp file so concurrent submissions cannot overwrite a shard.
    import os
    with tempfile.NamedTemporaryFile(dir=args.output, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with gzip.open(partial, "wt", encoding="utf8") as stream:
            json.dump(payload, stream, separators=(",", ":"))
        os.link(partial, dest)
    finally:
        partial.unlink(missing_ok=True)
    finish_panel(*report_args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--release", type=Path, help="Override the project's active simulation release")
    parser.add_argument("--policy", type=Path, help="Candidate main-model policy, defaults to 8941")
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-boards", action="store_true", help="Compatibility flag; final boards are always recorded")
    evaluate(parser.parse_args())
