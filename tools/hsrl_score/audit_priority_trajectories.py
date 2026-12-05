"""Find rule-verifiable sequencing and resource errors in complete natural recruit turns."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audit_chain_cases import compact_entry, strict_gain
from priority_transactions import ordered_transactions, redundant_freeze, remap, replay_order
from unified_economy_data import CARDS, END, NAMES, REFRESH, game, naturally_dominated, obs


def scan(source, output, part, parts, distance=1):
    if not 0 <= part < parts or distance < 1:
        raise ValueError("Invalid partition index or transaction distance")
    archive = json.loads((source / "result.json").read_bytes())
    traces = archive["tails"]
    label = archive["model"]
    output.mkdir(exist_ok=True, parents=True)
    count = Counter()
    records = []
    examples = []

    def add(state, seat, seed, t, k, family, good, bad, detail):
        if good == bad:
            return
        x = obs(game(state), seat)
        assert x[2][good] and x[2][bad]
        examples.append((seed, t, k, *x, good, bad, family))
        records.append(
            {
                "seed": seed,
                "turn": t,
                "step": k,
                "family": family,
                "good": NAMES[good],
                "bad": NAMES[bad],
                "detail": detail,
            }
        )

    with gzip.open(source / "snapshots.jsonl.gz", "rt") as f:
        for line in f:
            row = json.loads(line)
            seed, t, seat, s = (row[k] for k in ("seed", "turn", "seat", "state"))
            if seed % parts != part:
                continue
            moves = traces[f"{seed}-{t}"]
            if moves[-1] != END:
                count["incomplete"] += 1
                continue
            count["turns"] += 1
            g = game(s)
            frames = [s]
            entries = []
            for a in moves:
                assert g.legal_mask(seat)[a]
                entries.append(compact_entry(frames[-1], seat, a))
                if a != END:
                    g.step(seat, a)
                    frames.append(json.loads(g.state_json()))
            blocks = ordered_transactions(frames, moves, seat)
            for idx, (a, b) in enumerate(blocks):
                state = frames[a]
                p = state["players"][seat]
                action = moves[a]
                kind = NAMES[action].split("(")[0].split(" {")[0]
                count["opportunity_" + kind] += 1
                card = entries[a]["cid"]
                if a + 1 < len(moves) and NAMES[action] == "Freeze" and moves[a + 1] == REFRESH:
                    count["freeze_refresh"] += 1
                    if redundant_freeze(state, seat):
                        add(
                            state,
                            seat,
                            seed,
                            t,
                            a,
                            "redundant_freeze",
                            REFRESH,
                            action,
                            "same full state, action and freeze quota saved",
                        )
                if (card in CARDS.values() and kind in ("Play", "Buy")) or (
                    action == REFRESH and p["gold"] == 0 and p["free_refreshes"]
                ):
                    if card == CARDS["coin"] and kind == "Play" and p["gold"] == 0 and t <= 4:
                        count["early_zero_coin"] += 1
                        tail = [v["action"] for v in entries[a + 1 :]]
                        if tail in (
                            ["Refresh", "Freeze", "EndTurn"],
                            ["Refresh", "EndTurn"],
                            ["EndTurn"],
                        ):
                            count["coin_tail_" + "-".join(tail)] += 1
                    if card == CARDS["armor"] and kind == "Play":
                        count[
                            "armor_high"
                            if p["armor"] > 5
                            else "armor_equal"
                            if p["armor"] == 5
                            else "armor_low"
                        ] += 1
                    result = naturally_dominated(
                        {"state": state, "turn": t, "seat": seat, "act": NAMES[action]},
                        entries[a:],
                        game(state),
                        p,
                        action,
                        card,
                    )
                    if result:
                        fam, alt = result
                        add(
                            state,
                            seat,
                            seed,
                            t,
                            a,
                            fam,
                            alt,
                            action,
                            "verified resource-preserving suffix",
                        )
                if idx + distance >= len(blocks):
                    continue
                # Every family can enter the search. Swapping straight refreshes
                # or two purchases adds many aliases but no useful new routes.
                n0, n1 = blocks[idx + distance]
                k2 = NAMES[moves[n0]].split("(")[0].split(" {")[0]
                if kind == k2 and kind in ("Refresh", "Buy", "Sell"):
                    continue
                if not ({kind, k2} & {"Play", "Activate", "Magnetize", "HeroPower", "Sell"}):
                    continue
                order = [(n0, n1), *blocks[idx : idx + distance]]
                result = replay_order(frames, moves, seat, order)
                if result is None:
                    continue
                first, v = result
                count["legal_swap"] += 1
                gain = strict_gain(frames[n1], v, seat)
                loss = strict_gain(v, frames[n1], seat)
                if not (gain or loss):
                    continue
                for step in range(n1, len(moves) - 1):
                    mapped = remap(frames[step], v, seat, moves[step])
                    if mapped is None:
                        break
                    trial = game(v)
                    if not trial.legal_mask(seat)[mapped]:
                        break
                    trial.step(seat, mapped)
                    v = json.loads(trial.state_json())
                else:
                    better = strict_gain(frames[-1], v, seat)
                    worse = strict_gain(v, frames[-1], seat)
                    if better or worse:
                        good, bad = (first, action) if better else (action, first)
                        same_direction = bool(gain) == bool(better)
                        random_prefix = frames[a]["rng"] != frames[n1]["rng"]
                        family = "sequence_gain" if better else "sequence_control"
                        if random_prefix or not same_direction:
                            # A difference on one realized roll can depend on an unseen shop.
                            family = "realized_" + family
                        add(
                            state,
                            seat,
                            seed,
                            t,
                            a,
                            family,
                            good,
                            bad,
                            {
                                "first": entries[a],
                                "second": entries[n0],
                                "distance": distance,
                                "random_prefix": random_prefix,
                                "prefix_agrees_with_turn_end": same_direction,
                                "gain": better or worse,
                            },
                        )
    out = output / f"scan-{part}"
    if out.with_suffix(".json").exists():
        raise FileExistsError(out.with_suffix(".json"))
    if examples:
        names = ("seed", "turn", "step", "features", "cards", "mask", "good", "bad", "family")
        with out.with_suffix(".npz").open("wb") as stream:
            np.savez_compressed(stream, **dict(zip(names, map(np.stack, zip(*examples)))))
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "counts": count,
                "examples": records,
                "model": label,
                "policy_sha256": archive["sha256"],
                "engine": archive["engine"],
                "bank": archive["bank"],
                "transaction_distance": distance,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(count, Counter(r["family"] for r in records), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "source", type=Path, help="Directory containing result.json and snapshots.jsonl.gz"
    )
    cli.add_argument("output", type=Path)
    cli.add_argument("--part", type=int, default=0)
    cli.add_argument("--parts", type=int, default=1)
    cli.add_argument(
        "--distance",
        type=int,
        default=1,
        help="Number of transactions crossed by the promoted move",
    )
    args = cli.parse_args()
    scan(args.source, args.output, args.part, args.parts, args.distance)
