"""Review positive natural routes that the unified head should leave available."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from unified_economy_eval import Policies, chain, write
from unified_economy_data import (
    ACTIONS, CARD_INDEX, CARDS, CATALOG, NAMES, REFRESH, RE_BUY, RE_PLAY,
    apply, effect_signature, game, obs, player, rows_at,
)


def categories(row, trace):
    state, seat = row["state"], row["seat"]
    before = state["players"][seat]
    if state["phase"] != "Recruit" or before["pending"] or not trace:
        return
    action = row["act"]
    card = CARD_INDEX.get((row.get("card") or {}).get("id"), -1)
    play = RE_PLAY.fullmatch(action)
    if play and card == CARDS["armor"]:
        branch = game(state)
        apply(branch, seat, ACTIONS[action])
        after = player(branch, seat)
        if after["armor"] > before["armor"]:
            return "useful_armor_gain"
        if after["armor"] <= before["armor"]:
            colored = dict(before, armor=after["armor"])
            if effect_signature(colored) != effect_signature(after):
                return "armor_synergy"
    elif play and card == CARDS["apple"]:
        for following in trace[1:]:
            if following["action"] == "Refresh":
                return
            if RE_BUY.fullmatch(following["action"]) and CATALOG.get(
                CARD_INDEX.get(following.get("card"), -1), {}
            ).get("kind") == "minion":
                return "apple_buff_realized"
    elif play and card == CARDS["brann"]:
        branch = game(state)
        for following in trace[:-1]:
            apply(branch, seat, ACTIONS[following["action"]])
        after = player(branch, seat)
        if after["stats"]["battlecries_triggered"] > before["stats"]["battlecries_triggered"]:
            return "brann_followed_by_battlecry"
    elif play and card == CARDS["coin"] and row["turn"] <= 4 and before["gold"] in (1, 2):
        branch = game(state)
        permit = branch.legal_mask(seat)
        apply(branch, seat, ACTIONS[action])
        nxt = branch.legal_mask(seat)
        for following in trace[1:3]:
            index = ACTIONS[following["action"]]
            if RE_BUY.fullmatch(following["action"]) and not permit[index] and nxt[index]:
                return "coin_completed_purchase"
    elif ACTIONS[action] == REFRESH and before["gold"] == 0 and before["free_refreshes"]:
        branch = game(state)
        apply(branch, seat, REFRESH)
        if effect_signature(before) != effect_signature(player(branch, seat)):
            return "refresh_trigger"
        if trace[-1].get("frozen") and any(x["action"] == "Freeze" for x in trace[1:]):
            return "refresh_and_freeze"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("project","work","candidate","output"):
        parser.add_argument(field,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(5)
    policy = Policies(args.project, args.candidate, cpu=True)
    archive = args.work.parent / "37.2-v14-3680-decision-audit-20261204"
    included = []
    seen = set()
    for source, count in ((archive, 4),(args.work, 3)):
        for row, trace in rows_at(source,count):
            label = categories(row, trace)
            if label is None:
                continue
            group = (label,row["seed"],row["turn"])
            if group in seen:
                continue
            seen.add(group)
            included.append((label,row))
    print("positive controls", Counter(label for label,_ in included),flush=True)
    details = []
    for start in range(0,len(included),32):
        choices = included[start:start+32]
        inputs = [obs(game(r["state"]), r["seat"]) for _,r in choices]
        raw, old, new = policy.infer(tuple(np.stack([x[n] for x in inputs]) for n in range(3)))
        for i,(label,row) in enumerate(choices):
            old_act, new_act = (int(arr[i].argmax()) for arr in (old,new))
            logged = ACTIONS[row["act"]]
            detail = dict(category=label,seed=row["seed"],turn=row["turn"],logged=NAMES[logged],
                incumbent=NAMES[old_act],candidate=NAMES[new_act],matched_replay=old_act==logged)
            if old_act==logged and new_act!=old_act:
                detail["candidate_line"]=chain(policy,row["state"],row["seat"],2)
                detail.update(old_score=float(old[i,logged]), new_score=float(new[i,logged]))
            details.append(detail)
    summary = {}
    for z in details:
        key = z["category"]
        counts=summary.setdefault(key, Counter())
        counts["states"]+=1
        counts["baseline_confirmed"]+=int(z["matched_replay"])
        counts["chosen_action_changed"]+=int("candidate_line" in z)
    output = dict(sample=summary, cases=details, inference="CPU FP32; only matched incumbent greedies counted")
    write(args.output/"positive-controls.json",output)
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    main()
