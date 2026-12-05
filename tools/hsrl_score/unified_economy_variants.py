"""Matched scenario variants sourced from full natural states and checked by the engine."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import chain
import json
from pathlib import Path
import sys

import numpy as np
import taverngym as tg
from taverngym.entity_policy import EntityPolicy
import torch

from unified_economy_data import (
    ACTIONS, CARDS, CATALOG, CARD_IDS, Dataset, END, REFRESH, RE_BUY, RE_PLAY,
    apply, cid, effect_signature, enabled_purchase, game, obs, player, purchase_route, rows_at,
)


def spell_effect_isolated(before, after, lesson):
    prior = deepcopy(before)
    if lesson == "armor_play":
        prior["armor"] = after["armor"]
    return effect_signature(prior, ignore_brann=lesson == "brann") == effect_signature(
        after, ignore_brann=lesson == "brann")


def targets(row, state):
    seat = row["seat"]
    initial = state["players"][seat]
    turn = row["turn"]
    if state["phase"] != "Recruit" or initial["pending"] or initial["owed"] or initial["hand_queue"]:
        return
    if not 1 <= turn or len(initial["hand"]) >= 9:
        return
    probe = game(state)
    legal = obs(probe, seat)[2]
    records = []
    hand_battlecry = any("battlecry:" in CATALOG.get(cid(h), {}).get("text", "").lower()
                        for h in initial["hand"])
    for slot, held in enumerate(initial["hand"]):
        card = cid(held)
        action = ACTIONS[f"Play {{ hand: {slot}, pos: 0 }}"]
        if not legal[action]:
            continue
        if card == CARDS["coin"] and 2 <= turn <= 4:
            if initial["gold"] in (1, 2):
                if enabled_purchase(state, seat, action, legal):
                    records.append(("coin_purchase", -1, action, 0.8))
                else:
                    records.append(("control", -1, -1, 1.0))
            if initial["gold"] == 0 and legal[END] and len(initial["board"]) <= 3:
                applied = game(state)
                apply(applied, seat, action)
                after = player(applied, seat)
                next_legal = applied.legal_mask(seat)
                spend = (a for n, a in ACTIONS.items() if RE_BUY.fullmatch(n) or n.startswith("HeroPower(") or n == "Upgrade")
                if not any(next_legal[a] and not legal[a] for a in spend):
                    if spell_effect_isolated(initial, after, "coin_waste"):
                        records.append(("coin_waste", action, END, 1.0))
                        if initial["free_refreshes"] and legal[REFRESH]:
                            apply(applied, seat, REFRESH)
                            if spell_effect_isolated(initial, player(applied, seat), "refresh"):
                                records.append(("refresh", REFRESH, END, 1.0))
        if card == CARDS["armor"] or card == CARDS["brann"]:
            kind = "armor_play" if card == CARDS["armor"] else "brann"
            applied = game(state)
            apply(applied, seat, action)
            after = player(applied, seat)
            if kind == "armor_play" and initial["armor"] < 5:
                records.append(("control", -1, -1, 2.0))
                continue
            if kind == "brann" and (hand_battlecry or initial["gold"] >= 3):
                records.append(("control", -1, -1, 1.0))
                continue
            if spell_effect_isolated(initial, after, kind) and legal[END]:
                records.append((kind, action, END if initial["gold"] == 0 else -1, 1.0))
            else:
                records.append(("control", -1, -1, 3.0))
    for slot, offered in enumerate(initial["shop"]):
        if cid(offered) != CARDS["armor"]:
            continue
        buy = ACTIONS[f"Buy({slot})"]
        if not legal[buy] or initial["armor"] < 5:
            continue
        bought = game(state)
        apply(bought, seat, buy)
        intermediate = player(bought, seat)
        if not spell_effect_isolated(initial, intermediate, "armor_buy"):
            continue
        slot2 = len(intermediate["hand"]) - 1
        if slot2 < 0 or cid(intermediate["hand"][slot2]) != CARDS["armor"]:
            continue
        cast = ACTIONS[f"Play {{ hand: {slot2}, pos: 0 }}"]
        if not bought.legal_mask(seat)[cast]:
            continue
        apply(bought, seat, cast)
        outcome = player(bought, seat)
        if outcome["gold"] < initial["gold"] and outcome["armor"] <= initial["armor"]:
            if spell_effect_isolated(initial, outcome, "armor_buy"):
                records.append(("armor_buy", buy, -1, 1.0))
    return records


def prepare(project, archive, output, development):
    sys.path.insert(1, str(project / "artifacts/audits/37.2-autonomous-20261204/phase-c"))
    from armor_adapter import ArmorAdapter
    from economic_coach import Coach, apply_guidance
    torch.set_num_threads(6)
    path = project / "artifacts/audits/37.2-v14-hsrl-score-from3278-20261204/final-policy.pt"
    payload = torch.load(path, weights_only=True, map_location="cpu")
    model = EntityPolicy().eval()
    model.load_state_dict(payload["model"], strict=True)
    coach = Coach(ArmorAdapter(model)).eval()
    coach.net.load_state_dict(payload["policy"]["coach"], strict=True)
    coach.parent.net.load_state_dict(payload["policy"]["armor"], strict=True)
    collected = []
    use = Counter()
    capped = defaultdict(set)
    fresh = rows_at(development, 3) if development else ()
    for row, _ in chain(fresh, rows_at(archive, 4)):
        card = (row.get("card") or {}).get("id")
        p = row["state"]["players"][row["seat"]]
        t = row["turn"]
        seed = int(row["seed"])
        family = next((k for k, v in CARD_IDS.items() if v == card and k in ("armor", "brann", "coin")), None)
        if family is None and t <= 4 and any(cid(s) == CARDS["coin"] for s in p["hand"]):
            family = "coin"
        if family is None or (family == "coin" and t > 4):
            continue
        if seed in capped[family] or len(capped[family]) >= (60 if family != "brann" else 28):
            continue
        capped[family].add(seed)
        options = {
            "armor": [{"armor": value} for value in (3, 5, 8)],
            "coin": [{"gold": amount, "free_refreshes": int(seed % 3 == 0)} for amount in (0,1,2)],
            "brann": [{"gold": amount} for amount in (0,2,4)],
        }[family]
        if RE_BUY.fullmatch(row["act"]) and family == "armor":
            options = [settings | {"gold": max(p["gold"], 3)} for settings in options]
        if RE_PLAY.fullmatch(row["act"]) and family == "armor" and p["gold"] > 0:
            options.append({"armor": 5, "gold": 0})
        for settings in options:
            variant = deepcopy(row["state"])
            state_player = variant["players"][row["seat"]]
            state_player.update(settings)
            labels = targets(row, variant)
            if labels:
                observed = obs(game(variant), row["seat"])
                collected.append((observed, seed, labels))
                use.update(kind for kind, *_ in labels)
                for kind, _, pick, _ in labels:
                    if kind == "coin_purchase":
                        after_coin, spend = purchase_route(variant, row["seat"], pick, observed[2])
                        collected.append((after_coin, seed, [("followup_buy", -1, spend, 1.0)]))
                        use["followup_buy"] += 1
    print("variant labels", len(collected), dict(use), flush=True)
    data = Dataset()
    for start in range(0, len(collected), 32):
        batch = collected[start:start+32]
        tensors = tuple(torch.from_numpy(np.stack([entry[0][k] for entry in batch])) for k in range(3))
        with torch.inference_mode():
            base = model(*tensors)
            old = apply_guidance(coach,base,*tensors,1.0,0.85)
        for i, (observed, seed, labels) in enumerate(batch):
            data.scores = np.stack((base.logits[i].numpy(),old.logits[i].numpy()))
            for kind, bad, pref, scale in labels:
                if pref < 0 and bad >= 0:
                    # Pick the incumbent's best other legal action. This leaves strategic
                    # ranking of ordinary actions to the incumbent.
                    alternatives = observed[2].astype(bool)
                    alternatives[bad] = False
                    viable = np.flatnonzero(alternatives)
                    if not len(viable):
                        continue
                    pref = int(viable[data.scores[1, viable].argmax()])
                data.add(observed,seed,kind,bad,pref,scale)
        print("scored", min(start+32,len(collected)), flush=True)
    detail = data.save(output)
    print({f"{kind}:{part}": n for (kind, part), n in sorted(detail.items())}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "archive", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--development", type=Path)
    args = parser.parse_args()
    prepare(args.project,args.archive,args.output,args.development)
