"""Measure access to scaling combinations at every real recruit decision."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
import taverngym as tg
from taverngym._core import BcArena, WarbandBank
from taverngym.ppo_train import make_model

from unified_economy import load_head
from unified_economy_data import CARD_INDEX, CATALOG


COMBINATIONS = {
    "rogers_with_spell_payoff": (("BG33_825", "BG34_692"), ("BG33_823",)),
    "spell_payoff_with_rogers": (("BG33_823",), ("BG33_825", "BG34_692")),
    "dragon_scaling": (("BG29_813", "BG34_Giant_314"), ("BG32_822",)),
    "demon_scaling": (("BG32_892",), ("BG26_523",)),
    "shield_scaling": (("PRE15_135699",), ("PRE15_134549",)),
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def scan(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert tg.build_info()["source_hash"] == "12fa9cbb4e90ee40"
    receipt = json.loads(args.endpoint.read_bytes())
    assert digest(args.policy) == receipt["policy_sha256"]
    expected_bank = receipt["config"]["branch"]["arena_plan"]["seven"]["bank_sha256"]
    if args.reference_arena:
        arena = json.loads(args.reference_arena.read_bytes())["arena"]
        assert arena["engine"] == tg.build_info()["source_hash"]
        assert arena["mode"] == "board-replay-t1" and arena["ghost_policy"] == "death-turn-board"
        expected_bank = arena["train_bank_sha256"]
    assert digest(args.bank) == expected_bank
    bundle = torch.load(args.policy, map_location="cpu", weights_only=True)
    net = make_model(bundle["model"], 256)
    guide = load_head(net, bundle["policy"])
    buy = guide.buy.cpu().numpy()
    # The vector observation reserves 0 for padding and uses catalog ID + 1.
    definitions = {
        key: ([i + 1 for i, card in CATALOG.items() if (card.get("normal") or card["id"]) in support],
              [CARD_INDEX[card] + 1 for card in next_cards])
        for key, (support, next_cards) in COMBINATIONS.items()
    }
    bank = WarbandBank(str(args.bank))
    counts = Counter()
    data = defaultdict(list)
    temp = args.output.with_suffix(".partial")
    assert not args.output.exists()
    with gzip.open(temp, "wt", encoding="utf8", compresslevel=2) as file:
        for start in range(args.start, args.start + args.games, 256):
            seeds = list(range(start, min(start + 256, args.start + args.games)))
            arena = BcArena.with_warbands(seeds, True, 8, bank, 7, 1, 0, "board-replay-t1")
            seen = set()
            while True:
                slots, f, c, m = arena.observe()
                slots = np.frombuffer(slots, dtype="<u4")
                if not len(slots):
                    break
                x = np.frombuffer(f, dtype="<f4").reshape(len(slots), tg.OBS_FLOATS)
                ids = np.frombuffer(c, dtype="<i4").reshape(len(slots), tg.OBS_CARDS)
                mask = np.frombuffer(m, dtype="u1").reshape(len(slots), tg.N_ACTIONS)
                chosen = mask.argmax(1)
                live = np.flatnonzero(mask.sum(1) > 1)
                counts["decisions"] += len(live)
                if len(live):
                    inputs = tuple(torch.from_numpy(buf[live]).cuda() for buf in (x, ids, mask))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = guide.apply(net(*inputs), *inputs).logits
                    chosen[live] = logits.argmax(1).cpu().numpy()
                    turns = np.rint(x[live, 0] * 20).astype(int)
                    board = ids[live, net.groups["board"][1]]
                    shop = ids[live, net.groups["shop"][1]]
                    buy_allowed = mask[np.ix_(live, buy)].astype(bool)
                    for category, (support, targets) in definitions.items():
                        present = np.isin(board, support).any(1)
                        offer = np.isin(shop, targets) & buy_allowed
                        for j in np.flatnonzero(present & offer.any(1) & (7 <= turns) & (turns <= 14)):
                            index = int(slots[live[j]])
                            mark = (index, category)
                            if mark in seen:
                                continue
                            seen.add(mark)
                            state = json.loads(arena.state_json(index))
                            assert state["phase"] == "Recruit"
                            seed = seeds[index]
                            alternatives = buy[offer[j]].tolist()
                            selected = int(chosen[live[j]])
                            p2 = float((logits[j] / 2).softmax(0)[alternatives].sum())
                            p3 = float((logits[j] / 3).softmax(0)[alternatives].sum())
                            profile = dict(category=category, seed=seed, seat=seed % 8, turn=int(turns[j]),
                                           actions=alternatives, original=selected, p2=p2, p3=p3)
                            file.write(json.dumps(dict(profile, state=state), separators=(",", ":")) + "\n")
                            data[category].append(profile)
                assert mask[np.arange(len(slots)), chosen].all()
                arena.step(chosen.tolist())
            results = json.loads(arena.results())
            assert [row["seed"] for row in results] == seeds
            assert all(1 <= row["rank"] <= 8 for row in results)
            counts["games"] += len(results)
    temp.replace(args.output)
    details = {}
    for category, rows in data.items():
        details[category] = dict(
            first_accesses=len(rows), chosen=sum(row["original"] in row["actions"] for row in rows),
            turns=Counter(row["turn"] for row in rows),
            p2_median=median(row["p2"] for row in rows), p3_median=median(row["p3"] for row in rows),
            fixed_state_expected_picks_t2=sum(row["p2"] for row in rows),
            fixed_state_expected_picks_t3=sum(row["p3"] for row in rows),
        )
    report = dict(iteration=receipt["iteration"], policy_sha256=receipt["policy_sha256"],
                  bank_sha256=expected_bank, start=args.start, counts=counts, finite_window=[7,14], details=details)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("policy", "endpoint", "bank", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--reference-arena", type=Path)
    scan(parser.parse_args())
