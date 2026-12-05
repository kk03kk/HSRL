"""Capture natural recruit chains for independently seeded decision audits."""

import argparse
from collections import defaultdict
import gzip
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import taverngym as tg
from taverngym._core import BcArena, WarbandBank
from taverngym.entity_policy import EntityPolicy
from taverngym.ppo_train import MODEL, make_model
import torch

from unified_economy import load_head


def atomic_json(path, payload):
    draft = path.with_suffix(".partial")
    draft.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")
    draft.replace(path)


def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert tg.build_info()["source_hash"] == "12fa9cbb4e90ee40"
    device = "cpu" if args.cpu else "cuda"
    if not args.cpu:
        assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name()
    args.output.mkdir(parents=True, exist_ok=True)
    ledger = json.loads(args.manifest.read_bytes())
    endpoint = json.loads(args.endpoint.read_bytes())
    with args.policy.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == endpoint["policy_sha256"]
    with args.bank.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == ledger["bank_sha256"]
    bundle = torch.load(args.policy, map_location="cpu", weights_only=True)
    assert bundle["iteration"] == endpoint["iteration"]
    if args.cpu:
        model = EntityPolicy(**MODEL).eval()
        model.load_state_dict(bundle["model"], strict=True)
    else:
        model = make_model(bundle["model"], 256)
    head = load_head(model, bundle["policy"])
    if args.smooth_boundaries:
        from smooth_economy_boundary import SmoothEconomyBoundary

        head = SmoothEconomyBoundary(head, args.smooth_boundaries)
    specs = ledger["games"]
    seeds = [record["seed"] for record in specs]
    seats = [record["seat"] for record in specs]
    assert len(seeds) == len(set(seeds)) <= 256
    arena = BcArena.with_warbands(seeds, True, 8, WarbandBank(str(args.bank)), 7, 1, 0,
                                 "board-replay-t1")
    moves = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)
    mode = "bare" if args.bare else "guided"
    snapshot_path = args.output / f"{mode}-snapshots-{args.shard}.jsonl.gz"
    partial = snapshot_path.with_suffix(".partial")
    assert not snapshot_path.exists()
    with gzip.open(partial, "wt", encoding="utf8", compresslevel=2) as stream, torch.inference_mode():
        while True:
            slots, f, c, m = arena.observe()
            slots = np.frombuffer(slots, dtype="<u4")
            if not len(slots):
                break
            features = np.frombuffer(f, dtype="<f4").reshape(len(slots), tg.OBS_FLOATS)
            cards = np.frombuffer(c, dtype="<i4").reshape(len(slots), tg.OBS_CARDS)
            masks = np.frombuffer(m, dtype="u1").reshape(len(slots), tg.N_ACTIONS)
            action = masks.argmax(axis=1)
            live = np.flatnonzero(masks.sum(axis=1) > 1)
            counts["decisions"] += len(live)
            if len(live):
                batch = tuple(torch.from_numpy(arr[live]).to(device) for arr in (features, cards, masks))
                with torch.autocast(device, dtype=torch.bfloat16, enabled=not args.cpu):
                    raw = model(*batch)
                    guided = head.apply(raw, *batch)
                bare_moves = raw.logits.argmax(1)
                guided_moves = guided.logits.argmax(1)
                counts["head_changes"] += int((bare_moves != guided_moves).sum())
                action[live] = (bare_moves if args.bare else guided_moves).cpu().numpy()
            assert masks[np.arange(len(slots)), action].all()
            for row, (slot, selected) in enumerate(zip(slots, action, strict=True)):
                game = int(slot)
                turn = round(float(features[row, 0]) * 20)
                actions = moves[game][turn]
                if not actions:
                    # Full-state capture after T8 rotates over three disjoint samples by default.
                    capture = (args.turns[0] <= turn <= args.turns[1] if args.turns else
                               turn <= 8 or (seeds[game] + turn) % 3 == 0)
                    if capture:
                        state = arena.state_json(game)
                        stream.write(json.dumps(dict(seed=seeds[game], seat=seats[game],
                                                     turn=turn))[:-1] + ',"state":' + state + "}\n")
                        counts["snapshots"] += 1
                actions.append(int(selected))
            arena.step(action.tolist())
    rows = json.loads(arena.results())
    for record, row in zip(specs, rows, strict=True):
        assert all(record[key] == row[key] for key in ("seed", "seat"))
        assert 1 <= row["rank"] <= 8
    partial.replace(snapshot_path)
    atomic_json(args.output / f"{mode}-trace-{args.shard}.json",
                dict(iteration=endpoint["iteration"], mode=mode, device=device, smooth_boundaries=args.smooth_boundaries,
                     split=ledger["split"], counts=counts,
                     games=[dict(seed=seeds[i], seat=seats[i], rank=row["rank"], moves=moves[i])
                            for i, row in enumerate(rows)]))
    print(ledger["split"], mode, args.shard, len(rows), dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("policy", "endpoint", "bank", "manifest", "output"):
        parser.add_argument(path, type=Path)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--bare", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--smooth-boundaries", type=float, default=0.0)
    parser.add_argument("--turns", type=int, nargs=2, metavar=("FIRST", "LAST"))
    main(parser.parse_args())
