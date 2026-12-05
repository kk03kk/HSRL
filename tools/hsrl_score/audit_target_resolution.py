"""Measure how often a better target shares the chosen target's encoded contents."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import taverngym as tg


def summarize(files):
    layout = dict(tg.layout())
    first = layout["A_CHOOSE"]
    count = layout["N_CHOICE"]
    item = layout["ITEM_F"]
    n_board = layout["N_BOARD"]
    n_items = layout["N_HAND"] + layout["N_SHOP"]
    start_card = 3 + layout["N_POWERS"] + 3 * layout["N_QUESTS"] + layout["N_SECRETS"] + n_board + n_items
    start_f = (layout["GLOBAL_F"] + layout["N_QUESTS"] * layout["QUEST_F"] + layout["PENDING_KINDS"]
               + n_board * layout["MINION_F"] + n_items * item)
    counts, sources = Counter(), Counter()
    for path in files:
        with np.load(path) as data:
            if not data.files:
                continue
            cards = data["cards"]
            feats = data["features"][:, start_f:start_f+count*item].reshape(-1, count, item)
            chosen = data["original"] - first
            masks = data["mask"][:, first:first+count].astype(bool)
            labels = data["preference"][:, first:first+count]
        for row, pick in enumerate(chosen):
            ids = cards[row, start_card:start_card+count]
            menu = np.flatnonzero(masks[row])
            assert 0 <= pick < count and pick in menu and len(menu) > 1
            keys = [(int(ids[i]), feats[row, i].tobytes()) for i in range(count)]
            counts["states"] += 1
            counts["same_card_in_menu"] += len(set(ids[menu])) < len(menu)
            counts["identical_content_in_menu"] += len({keys[i] for i in menu}) < len(menu)
            good = np.flatnonzero(labels[row] > 0)
            if len(good):
                counts["improvable_states"] += 1
                counts["improvable_chosen_has_same_card_alternative"] += any(ids[i] == ids[pick] for i in good)
                counts["improvable_chosen_has_identical_alternative"] += any(keys[i] == keys[pick] for i in good)
                counts["only_identical_better_alternatives"] += all(keys[i] == keys[pick] for i in good)
                sources[int(cards[row, 4])] += 1
    return dict(counts=dict(counts), improved_source_cards=dict(sources))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("datasets", nargs="+", type=Path)
    args = parser.parse_args()
    report = summarize(args.datasets)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)
    print(report)
