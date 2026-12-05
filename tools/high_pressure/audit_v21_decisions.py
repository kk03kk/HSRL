"""Run paired development games, phase swaps and same-state policy probes."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import taverngym as tg
from taverngym._core import BcArena, WarbandBank
from taverngym.ppo_train import inputs, make_model, model_output


def read(path):
    return json.loads(Path(path).read_bytes())


def verify(path, digest):
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {path}")
    return Path(path)


def emit(stream, row):
    stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def policy_refs(campaign):
    refs = [read(campaign / "initial.json")]
    for stage in range(1, 4):
        refs.append(read(campaign / f"stage-{stage:02}/results.json")["checkpoint"])
    return refs


def load_models(campaign):
    return {ref["iteration"]: load_policy(ref) for ref in policy_refs(campaign)}


def load_policy(ref):
    weights = torch.load(verify(ref["policy"], ref["policy_sha256"]), map_location="cpu", weights_only=True)
    assert weights["iteration"] == ref["iteration"] and weights["policy"]["schema"] == "main-model-only"
    return make_model(weights["model"], 256).eval()


def midpoint(left, right):
    """Average only learned parameters. Require all inference buffers to match."""
    weights = left.state_dict()
    parameters = dict(left.named_parameters())
    for name, other in right.state_dict().items():
        if name in parameters:
            weights[name] = torch.lerp(weights[name], other, 0.5)
        elif not torch.equal(weights[name], other):
            raise ValueError(f"Incompatible inference buffer {name}")
    return make_model(weights, 256).eval()


def scores(model, features, cards, mask, rows):
    batch = inputs(features[rows], cards[rows], mask[rows])
    return model_output(model, *batch, "bf16").logits.float().cpu().numpy()


@torch.inference_mode()
def run(args):
    plan = read(args.campaign / "v21.json")
    field = read(args.field)["arena"] if args.field else plan["arena"]
    runtime = Path.cwd()
    assert Path(tg.__file__).resolve().parent == (runtime / "package/taverngym").resolve()
    assert tg.build_info()["source_hash"] == field["engine"] and tg.build_is_current(str(runtime / "source"))
    wheel = read(runtime / "wheel.json")
    verify(wheel["wheel"], field["wheel_sha256"])
    verify(runtime / "package/taverngym/_core.abi3.so", wheel["native_sha256"])
    manifest = read(verify(runtime / "pools/manifest.json", field["pool_manifest_sha256"]))
    split = manifest["splits"][args.bank_split]
    bank_digest = field[f"{args.bank_split}_bank_sha256"]
    bank_file = verify(runtime / "pools" / split["path"], bank_digest)
    seeds = list(range(args.first_seed, args.first_seed + args.games))
    lock = read(args.campaign / "panels.json")
    reserved = {s["seed"] for p in lock["panels"] for s in read(verify(p["path"], p["sha256"]))}
    for split in manifest["splits"].values():
        reserved.update(r["seed"] for t in split["turns"].values() for r in t["provenance"])
    assert not set(seeds).intersection(reserved)
    for low, high in (lock["scheduled_train_seeds"], lock["reserved_train_spares"]):
        assert seeds[-1] < low or seeds[0] >= high
    assert 0 < args.games <= 256 and torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    models = load_models(args.campaign)
    if args.midpoint:
        models[0] = midpoint(models[6984], models[7729])
    primary = models[args.early]
    shop_slice, hand_slice = (primary.groups[k][1] for k in ("shop", "hand"))
    catalog = {c["cid"]+1: c["id"] for c in json.loads(tg.catalog_json())}
    opening_card = None
    if args.opening_buy:
        if args.bank_split != "train" or args.trace or args.compact_freeze:
            raise ValueError("Opening interventions require a separate development arm")
        opening_card, = [idx for idx, card in catalog.items() if card == args.opening_buy]
    opening_seen, interventions = set(), {}
    arena = BcArena.with_warbands(seeds, True, 8, WarbandBank(str(bank_file)), 7, 1, 0, field["mode"])
    args.out.mkdir(parents=True, exist_ok=False)
    moves = [defaultdict(list) for _ in seeds]
    teacher = None
    if args.compact_freeze:
        from verified_freeze import FreezeTeacher

        if args.early != args.late or args.trace:
            raise ValueError("The paired teacher check uses one policy and records executed moves")
        teacher = FreezeTeacher()
    with ExitStack() as stack:
        if args.trace:
            trace = stack.enter_context(gzip.open(args.out / "choices.jsonl.gz", "wt", compresslevel=1))
            states = stack.enter_context(gzip.open(args.out / "states.jsonl.gz", "wt", compresslevel=1))
        tick = 0
        while True:
            slots, f, c, m = arena.observe()
            slots = np.frombuffer(slots, "<u4")
            n = len(slots)
            if not n:
                break
            features = np.frombuffer(f, "<f4").reshape(n, tg.OBS_FLOATS)
            cards = np.frombuffer(c, "<i4").reshape(n, tg.OBS_CARDS)
            mask = np.frombuffer(m, "u1").reshape(n, tg.N_ACTIONS)
            legal_count = mask.sum(1)
            assert legal_count.min() > 0
            turns = np.rint(features[:, 0] * 20).astype(int)
            policy = np.where(turns < args.switch_turn, args.early, args.late)
            action = mask.argmax(1)
            logits = np.zeros(mask.shape, np.float32)
            for index in np.unique(policy):
                subset = np.flatnonzero((policy == index) & (legal_count > 1))
                if len(subset):
                    logits[subset] = scores(models[index], features, cards, mask, subset)
                    action[subset] = logits[subset].argmax(1)
            if teacher is not None:
                def choose(floats, ids, legal):
                    return model_output(primary, *inputs(floats, ids, legal), "bf16").logits.argmax(1).cpu().numpy()

                teacher.shorten(arena, slots, seeds, action, mask, choose)
            if opening_card is not None:
                for row in np.flatnonzero((turns == 1) & mask[:, 8:16].any(1)):
                    slot = int(slots[row])
                    if slot in opening_seen:
                        continue
                    opening_seen.add(slot)
                    offers = np.flatnonzero((cards[row, shop_slice] == opening_card) & mask[row, 8:16]) + 8
                    if len(offers):
                        selected = int(offers[logits[row, offers].argmax()])
                        interventions[seeds[slot]] = [int(action[row]), selected]
                        action[row] = selected
            assert mask[np.arange(n), action].all()
            # On the same resident states, compare every endpoint at its actual training temperature.
            probes = {}
            if args.common and tick % 11 == 0:
                sample = np.flatnonzero(legal_count > 1)
                if len(sample):
                    for index, model in models.items():
                        other = scores(model, features, cards, mask, sample)
                        for row, result in zip(sample, other, strict=True):
                            probes.setdefault(row, {})[index] = result[mask[row].astype(bool)].tolist()
            for row, slot in enumerate(slots):
                seed, turn = seeds[slot], int(turns[row])
                sequence = moves[slot][turn]
                if args.trace:
                    ids = np.flatnonzero(mask[row])
                    emit(trace, dict(seed=seed, turn=turn, step=len(sequence), a=int(action[row]),
                                     legal=ids.tolist(), scores=logits[row, ids].tolist(), probes=probes.get(row),
                                     gold=round(float(features[row, 7])*10), tier=round(float(features[row, 10])*6),
                                     free=round(float(features[row, 14])*3), shop=cards[row, shop_slice].tolist(),
                                     hand=cards[row, hand_slice].tolist()))
                    if not sequence and seed % 8 == (seed // 8) % 8 and 4 <= turn <= 11:
                        states.write('{"seed":%d,"seat":%d,"turn":%d,"state":%s}\n' %
                                     (seed, seed % 8, turn, arena.state_json(int(slot))))
                sequence.append(int(action[row]))
            arena.step(action.tolist())
            tick += 1
    games = []
    for i, row in enumerate(json.loads(arena.results())):
        assert (row["seed"], row["seat"]) == (seeds[i], seeds[i] % 8)
        assert 1 <= row["rank"] <= 8 and not row["warband"]["repeats"]
        assert sum(map(len, moves[i].values())) == row["actions"]
        games.append({k: row[k] for k in ("seed", "seat", "lobby", "rank", "rounds", "budget_turns")} |
                     {"moves": moves[i]})
    result = dict(engine=field["engine"], bank_sha256=bank_digest, early=args.early,
                  late=args.late, switch_turn=args.switch_turn, bank_split=args.bank_split,
                  policy_hashes={r["iteration"]: r["policy_sha256"] for r in policy_refs(args.campaign)},
                  midpoint=args.midpoint,
                  split="development" if args.bank_split == "train" else "research-confirmation", games=games,
                  teacher=dict(teacher.counts) if teacher is not None else None,
                  opening_buy=args.opening_buy, opening_offers=interventions, catalog=catalog)
    (args.out / "result.json").write_text(json.dumps(result, separators=(",", ":")), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("campaign", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--field", type=Path)
    parser.add_argument("--bank-split", choices=("train", "holdout"), default="train")
    parser.add_argument("--first-seed", type=int, required=True)
    parser.add_argument("--games", type=int, default=256)
    parser.add_argument("--early", type=int, required=True)
    parser.add_argument("--late", type=int, required=True)
    parser.add_argument("--switch-turn", type=int, default=9)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--common", action="store_true")
    parser.add_argument("--midpoint", action="store_true")
    parser.add_argument("--compact-freeze", action="store_true")
    parser.add_argument("--opening-buy", help="Force this legal card at the first T1 shop decision when offered")
    run(parser.parse_args())
