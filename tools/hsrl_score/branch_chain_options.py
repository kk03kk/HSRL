"""Measure whole-game returns after one legal deviation on natural develop seeds."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import random

import numpy as np
import taverngym as tg
from taverngym._core import BcArena, WarbandBank
from taverngym.ppo_train import make_model
import torch

from measure_chain_options import alternatives
from unified_economy import load_head
from unified_economy_data import game, obs


def cases(research, per_category):
    candidates = defaultdict(list)
    for index in range(3):
        trace = json.loads((research / f"guided-trace-{index}.json").read_bytes())
        moves = {row["seed"]: row["moves"] for row in trace["games"]}
        with gzip.open(research / f"guided-snapshots-{index}.jsonl.gz", "rt", encoding="utf8") as stream:
            for row in map(json.loads, stream):
                state, seed, seat, turn = (row[key] for key in ("state", "seed", "seat", "turn"))
                if state["phase"] != "Recruit" or turn not in (1, 3) and turn < 7:
                    continue
                actual = moves[seed][str(turn)][0]
                legal = obs(game(state), seat)[2]
                for name, options in alternatives(state, seat, legal):
                    if name == "T1_crew" or actual in options:
                        continue
                    candidates[name].append(dict(seed=seed, seat=seat, turn=turn, category=name,
                                                state=state, original=actual, options=options))
    rng = random.Random(4084)
    result, seen = [], set()
    for name, rows in sorted(candidates.items()):
        rng.shuffle(rows)
        chosen = 0
        for row in rows:
            if row["seed"] not in seen:
                seen.add(row["seed"])
                result.append(row)
                chosen += 1
            if chosen == per_category:
                break
    return result, {name: len(rows) for name, rows in candidates.items()}


@torch.inference_mode()
def play(net, head, bank, panel, branch):
    arena = BcArena.with_warbands([row["seed"] for row in panel], True, 8, bank, 7, 1, 0, "board-replay-t1")
    anchor, changed = set(), {}
    while True:
        slots, f, c, m = arena.observe()
        slots = np.frombuffer(slots, dtype="<u4")
        if not len(slots):
            break
        features = np.frombuffer(f, dtype="<f4").reshape(len(slots), tg.OBS_FLOATS)
        cards = np.frombuffer(c, dtype="<i4").reshape(len(slots), tg.OBS_CARDS)
        legal = np.frombuffer(m, dtype="u1").reshape(len(slots), tg.N_ACTIONS)
        moves = legal.argmax(1)
        live = np.flatnonzero(legal.sum(1) > 1)
        if len(live):
            batch = tuple(torch.from_numpy(a[live]).cuda() for a in (features, cards, legal))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = head.apply(net(*batch), *batch).logits.cpu().numpy()
            moves[live] = logits.argmax(1)
            for i, row in enumerate(live):
                index = int(slots[row])
                spec = panel[index]
                if index in anchor or round(float(features[row, 0])*20) != spec["turn"]:
                    continue
                current = json.loads(arena.state_json(index))
                assert current == spec["state"], (spec["seed"], spec["turn"])
                assert spec["original"] == moves[row], (spec["seed"], spec["turn"])
                anchor.add(index)
                if branch:
                    option = max(spec["options"], key=logits[i].__getitem__)
                    assert legal[row, option]
                    moves[row] = option
                    changed[index] = option
        assert legal[np.arange(len(slots)), moves].all()
        arena.step(moves.tolist())
    assert len(anchor) == len(panel)
    result = json.loads(arena.results())
    for row, expected in zip(result, panel, strict=True):
        assert all(row[k] == expected[k] for k in ("seed", "seat"))
        assert 1 <= row["rank"] <= 8
    return result, changed


def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert tg.build_info()["source_hash"] == "12fa9cbb4e90ee40"
    assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name()
    endpoint = json.loads(args.endpoint.read_bytes())
    with args.policy.open("rb") as stream:
        assert endpoint["policy_sha256"] == file_digest(stream, "sha256").hexdigest()
    with args.bank.open("rb") as stream:
        assert endpoint["config"]["branch"]["arena_plan"]["seven"]["bank_sha256"] == file_digest(stream, "sha256").hexdigest()
    bundle = torch.load(args.policy, map_location="cpu", weights_only=True)
    policy = make_model(bundle["model"], 256)
    head = load_head(policy, bundle["policy"])
    panel, opportunities = cases(args.research, args.per_category)
    bank = WarbandBank(str(args.bank))
    results = []
    reward = (1, .5, 0, -.1, -.2, -.4, -.7, -1)
    for lo in range(0, len(panel), 256):
        subset = panel[lo:lo+256]
        base, _ = play(policy, head, bank, subset, False)
        fork, choice = play(policy, head, bank, subset, True)
        for i, (spec, left, right) in enumerate(zip(subset, base, fork, strict=True)):
            assert (left["seed"], left["lobby"]) == (right["seed"], right["lobby"])
            one, two = (row["rank"] for row in (left, right))
            results.append({key: spec[key] for key in ("seed", "seat", "turn", "category", "original")}
                           | dict(base=one, branch=two, choice=choice[i], lobby=left["lobby"],
                                  score_delta=round(reward[two-1] - reward[one-1], 6)))
    summary = {}
    for name in sorted(opportunities):
        rows = [row for row in results if row["category"] == name]
        summary[name] = dict(n=len(rows), opportunities=opportunities[name],
                             sign=dict(Counter((x["score_delta"] > 0) - (x["score_delta"] < 0) for x in rows)),
                             mean_delta=sum(row["score_delta"] for row in rows)/len(rows) if rows else None)
    output = dict(iteration=bundle["iteration"], split="development", design="one forced legal action, frozen policy now operates",
                  estimates=summary, games=results)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("policy", "endpoint", "bank", "research", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--per-category", type=int, default=32)
    main(p.parse_args())
