"""Measure reachable legal alternatives in naturally sampled recruit states."""

import argparse
from collections import defaultdict
import gzip
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median

import numpy as np
import taverngym as tg
from taverngym.entity_policy import EntityPolicy
from taverngym.ppo_train import MODEL
import torch

from audit_chain_cases import item_key
from unified_economy import load_head
from unified_economy_data import ACTIONS, CARD_INDEX, CATALOG, game, obs


def alternatives(state, seat, legal):
    p = state["players"][seat]
    turn = state["turn"]
    shops = {}
    for slot, entry in enumerate(p["shop"]):
        action = ACTIONS.get(f"Buy({slot})")
        cid = item_key(entry["item"])
        if action is not None and legal[action] and cid >= 0:
            shops[action] = cid
    crew, apple = (CARD_INDEX[key] for key in ("PRE15_136260", "BG28_966"))
    if turn == 1 and p["gold"] == 3 and crew in shops.values() and apple in shops.values():
        for name, cid in (("T1_apple", apple), ("T1_crew", crew)):
            yield name, [action for action, card in shops.items() if card == cid]
    if turn == 3 and p["gold"] == 5 and crew in shops.values():
        if any(CATALOG[c]["kind"] == "minion" and c != crew for c in shops.values()):
            yield "T3_crew_opening", [action for action, card in shops.items() if card == crew]
    if turn < 7:
        return
    owned = {CATALOG[u["card"] & 65535].get("normal") or CATALOG[u["card"] & 65535]["id"] for u in p["board"]}
    for name, support, goal in (
        ("rogers_with_spell_payoff", ("BG33_825", "BG34_692"), ("BG33_823",)),
        ("spell_payoff_with_rogers", ("BG33_823",), ("BG33_825", "BG34_692")),
        ("dragon_scaling", ("BG29_813", "BG34_Giant_314"), ("BG32_822",)),
        ("demon_scaling", ("BG32_892",), ("BG26_523",)),
        ("shield_scaling", ("PRE15_135699",), ("PRE15_134549",)),
    ):
        picks = [action for action, cid in shops.items() if CATALOG[cid]["id"] in goal]
        if picks and owned.intersection(support):
            yield name, picks


@torch.inference_mode()
def measure(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    endpoint = json.loads(args.endpoint.read_bytes())
    with args.policy.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == endpoint["policy_sha256"]
    assert tg.build_info()["source_hash"] == "12fa9cbb4e90ee40"
    bundle = torch.load(args.policy, map_location="cpu", weights_only=True)
    model = EntityPolicy(**MODEL).eval()
    model.load_state_dict(bundle["model"], strict=True)
    head = load_head(model, bundle["policy"])
    examples, witnesses = [], []
    counts = defaultdict(int)
    for file in sorted(args.research.glob("guided-snapshots-*.jsonl.gz")):
        idx = int(file.name.split("-")[2].split(".")[0])
        receipt = json.loads((args.research/f"guided-trace-{idx}.json").read_bytes())
        moves = {row["seed"]: row["moves"] for row in receipt["games"]}
        with gzip.open(file, "rt", encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                state, seed, seat, turn = (row[key] for key in ("state", "seed", "seat", "turn"))
                if state["phase"] != "Recruit" or (turn not in (1, 3) and turn < 7):
                    continue
                counts[turn] += 1
                board = obs(game(state), seat)
                for name, picks in alternatives(state, seat, board[2]):
                    examples.append(board)
                    witnesses.append(dict(category=name, turn=turn, seed=seed, actions=picks,
                                          actual=int(moves[seed][str(turn)][0])))
    data = defaultdict(list)
    for lo in range(0, len(examples), 128):
        batch = tuple(torch.from_numpy(np.stack(field)) for field in zip(*examples[lo:lo+128], strict=True))
        raw = model(*batch)
        full = head.apply(raw, *batch).logits
        for index, row in enumerate(witnesses[lo:lo+128]):
            subset = row["actions"]
            scores = {
                f"{name}_t{t:g}": float((logits[index] / t).softmax(0)[subset].sum())
                for name, logits in (("bare", raw.logits), ("guided", full))
                for t in (2.0, 2.5, 3.0)
            }
            scores["guided_logit_gap"] = float(full[index].max() - full[index, subset].max())
            data[row["category"]].append(dict(row, **scores))
    stats = {}
    for name, rows in data.items():
        stats[name] = dict(n=len(rows), observed=sum(row["actual"] in row["actions"] for row in rows),
                           median={key: median(row[key] for row in rows) for key in rows[0]
                                   if key.startswith(("bare_", "guided_"))})
    result = dict(iteration=endpoint["iteration"], policy=endpoint["policy_sha256"], device="cpu-fp32",
                  scope="first accessible recruit decision of sampled turn", scanned=dict(counts), data=stats)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("policy", "endpoint", "research", "output"):
        parser.add_argument(field, type=Path)
    measure(parser.parse_args())
