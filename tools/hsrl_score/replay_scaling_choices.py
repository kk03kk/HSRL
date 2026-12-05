"""Branch real single-game decisions at verified scaling opportunities."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random

import numpy as np
import torch
import taverngym as tg
from taverngym._core import BcArena, WarbandBank
from taverngym.ppo_train import make_model

from scan_scaling_opportunities import digest
from unified_economy import load_head
from score_v13 import paired_interval


HSRL = (1, .5, 0, -.1, -.2, -.4, -.7, -1)


def panel(folder, budget):
    found = defaultdict(list)
    for path in sorted(folder.glob("cases-*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf8") as stream:
            for row in map(json.loads, stream):
                if row["original"] not in row["actions"]:
                    found[row["category"]].append(row)
    rng = random.Random(468712)
    chosen, used = [], set()
    for category, rows in sorted(found.items(), key=lambda item: (len(item[1]), item[0])):
        rng.shuffle(rows)
        picked = 0
        for row in rows:
            if row["seed"] in used:
                continue
            chosen.append(row)
            picked += 1
            used.add(row["seed"])
            if picked == budget:
                break
    return chosen, {name: len(items) for name, items in found.items()}


@torch.inference_mode()
def play(model, head, bank, cases, override):
    arena = BcArena.with_warbands([x["seed"] for x in cases], True, 8, bank, 7, 1, 0, "board-replay-t1")
    matched = {}
    while True:
        slots, f, c, m = arena.observe()
        slots = np.frombuffer(slots, dtype="<u4")
        if not len(slots):
            break
        x = np.frombuffer(f, dtype="<f4").reshape(len(slots), tg.OBS_FLOATS)
        cards = np.frombuffer(c, dtype="<i4").reshape(len(slots), tg.OBS_CARDS)
        legal = np.frombuffer(m, dtype="u1").reshape(len(slots), tg.N_ACTIONS)
        moves = legal.argmax(1)
        live = np.flatnonzero(legal.sum(1) > 1)
        if len(live):
            batch = tuple(torch.from_numpy(b[live]).cuda() for b in (x, cards, legal))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = head.apply(model(*batch), *batch).logits
            moves[live] = logits.argmax(1).cpu().numpy()
            for j, row in enumerate(live):
                index = int(slots[row])
                case = cases[index]
                if index in matched or round(float(x[row, 0])*20) != case["turn"]:
                    continue
                if moves[row] != case["original"] or not legal[row, case["actions"]].all():
                    continue
                if json.loads(arena.state_json(index)) != case["state"]:
                    continue
                if override:
                    moves[row] = case["actions"][int(logits[j, case["actions"]].argmax())]
                matched[index] = int(moves[row])
        assert legal[np.arange(len(slots)), moves].all()
        arena.step(moves.tolist())
    rows = json.loads(arena.results())
    for case, row in zip(cases, rows, strict=True):
        assert (case["seed"], case["seat"]) == (row["seed"], row["seat"])
        assert 1 <= row["rank"] <= 8
    return rows, matched


def main(args):
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    assert tg.build_info()["source_hash"] == "12fa9cbb4e90ee40"
    checkpoint = json.loads(args.endpoint.read_bytes())
    assert checkpoint["policy_sha256"] == digest(args.policy)
    assert checkpoint["config"]["branch"]["arena_plan"]["seven"]["bank_sha256"] == digest(args.bank)
    source = torch.load(args.policy, map_location="cpu", weights_only=True)
    assert source["iteration"] == checkpoint["iteration"]
    model = make_model(source["model"], 256)
    guide = load_head(model, source["policy"])
    bank = WarbandBank(str(args.bank))
    chosen, counts = panel(args.cases, args.per_category)
    evidence, unmatched = defaultdict(list), Counter()
    assert chosen
    for start in range(0, len(chosen), 256):
        subset = chosen[start:start+256]
        left, a = play(model, guide, bank, subset, False)
        right, b = play(model, guide, bank, subset, True)
        for i, (p, l, r) in enumerate(zip(subset, left, right, strict=True)):
            tag = p["category"]
            assert l["lobby"] == r["lobby"]
            if i not in a or i not in b:
                unmatched[tag] += 1
                continue
            delta = round(HSRL[r["rank"]-1] - HSRL[l["rank"]-1], 6)
            evidence[tag].append(dict(seed=p["seed"], seat=p["seat"], lobby=l["lobby"], turn=p["turn"],
                                      before=l["rank"], after=r["rank"], original=a[i], branch=b[i], delta=delta))
    stats = {}
    for tag, rows in evidence.items():
        clusters = defaultdict(list)
        for row in rows:
            clusters[row["lobby"]].append(round(10 * row["delta"]))
        stats[tag] = dict(sampled=len(rows), eligible_unpicked=counts[tag], unmatched=unmatched[tag],
                          mean_delta=sum(r["delta"] for r in rows)/len(rows),
                          paired_95pct_ci=paired_interval(clusters, 6000, 468712),
                          sign=Counter((r["delta"] > 0) - (r["delta"] < 0) for r in rows))
    result = dict(checkpoint=source["iteration"], method="same-state single buy deviation", n=len(chosen),
                  stats=stats, unmatched=unmatched, evidence=evidence)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(dict(n=len(chosen), stats=stats, unmatched=unmatched)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("policy", "endpoint", "bank", "cases", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--per-category", type=int, default=72)
    main(parser.parse_args())
