"""Count exploratory decisions from the arrays passed to the PPO optimizer."""

from functools import lru_cache
import json

import numpy as np
import taverngym as tg


@lru_cache(maxsize=1)
def vocabulary():
    cards = {row["id"]: row["cid"] + 1 for row in json.loads(tg.catalog_json())}
    actions = {tg.action_name(i): i for i in range(tg.N_ACTIONS)}
    return cards, actions


def rollout_economy(batch, model):
    features, cards, legal, chosen = (batch[k] for k in ("features", "cards", "mask", "actions"))
    ids, actions = vocabulary()
    _, hand, n_hand, _ = model.groups["hand"]
    shop_features, shop, n_shop, stride = model.groups["shop"]
    play = np.array([actions[f"Play {{ hand: {i}, pos: 0 }}"] for i in range(n_hand)])
    buy = np.array([actions[f"Buy({i})"] for i in range(n_shop)])
    end, refresh = actions["EndTurn"], actions["Refresh"]
    turn, gold, armor, fee, free = (np.rint(features[:, i]*scale).astype(int)
                                    for i, scale in ((0, 20), (7, 10), (6, 20), (12, 2), (14, 3)))
    can_end = legal[:, end].astype(bool)
    no_buy = ~legal[:, buy].any(axis=1)
    close = can_end & (gold == 0) & no_buy

    def counts(condition, **options):
        return dict(opportunities=int(condition.sum()),
                    **{k:int((condition & v).sum()) for k, v in options.items()})

    result = {}
    for name, cid, condition in (
        ("high_armor", "BG28_500", can_end & (armor > 5) & (gold <= 1)),
        ("five_armor", "BG28_500", can_end & (armor == 5) & (gold <= 1)),
        ("zero_coin", "BG28_810", close),
        ("zero_apple", "BG28_966", close),
    ):
        available = (cards[:, hand] == ids[cid]) & legal[:, play].astype(bool)
        cast = (available & (chosen[:, None] == play)).any(axis=1)
        result[name] = counts(condition & available.any(axis=1), cast=cast, end=chosen == end)
    result["zero_free"] = counts(close & (fee == 0) & (free > 0) & legal[:, refresh].astype(bool),
                                 refresh=chosen == refresh, end=chosen == end)
    properties = features[:, shop_features].reshape(-1, n_shop, stride)
    gold_price = (properties[:, :, -1] == 0) & legal[:, buy].astype(bool)
    pirate = (cards[:, shop] == ids["PRE15_136260"]) & np.isclose(properties[:, :, 2], .4) & gold_price
    apple = (cards[:, shop] == ids["BG28_966"]) & np.isclose(properties[:, :, 2], .2) & gold_price
    other = (properties[:, :, 1] == 1) & np.isclose(properties[:, :, 2], .6) & gold_price
    selected_purchase = chosen[:, None] == buy
    ordinary_opening = (can_end & (gold == 3) & (turn == 1) & ~cards[:, hand].any(axis=1)
                        & ~cards[:, model.groups["board"][1]].any(axis=1))
    result["apple_pirate"] = counts(ordinary_opening & pirate.any(axis=1) & apple.any(axis=1) & other.any(axis=1),
                                    apple_first=(apple & selected_purchase).any(axis=1),
                                    pirate_first=(pirate & selected_purchase).any(axis=1))
    result["t3_pirate_plus_three"] = counts(can_end & (gold == 5) & (turn == 3) & pirate.any(axis=1) & other.any(axis=1),
                                           pirate_first=(pirate & selected_purchase).any(axis=1), refresh=chosen == refresh)
    result["sample"] = dict(decisions=len(chosen),
                            mean_selected_surprisal=float(-np.mean(batch["old_logp"], dtype=np.float64)))
    return result
