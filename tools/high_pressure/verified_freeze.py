"""Development teacher for a redundant Freeze followed by Refresh.

Only contract the policy's own two moves after replaying both routes from the
same full engine state. Keep source snapshots and labels outside formal PPO.
"""

from collections import Counter
import json

import numpy as np
import taverngym as tg


def equal_after_refresh(long_route, short_route, seat):
    """Require identical RNG, shop entities, pending actions and all other state.

    The longer route spent exactly one extra action and one Freeze press.
    Event text is diagnostic and does not drive subsequent game transitions.
    """
    a, b = json.loads(long_route.state_json()), json.loads(short_route.state_json())
    for state in (a, b):
        state.pop("log", None)
    for key in ("actions_this_turn", "freezes_this_turn"):
        if a["players"][seat].get(key, 0) != b["players"][seat].get(key, 0) + 1:
            return False
        a["players"][seat].pop(key, None)
        b["players"][seat].pop(key, None)
    return a == b


class FreezeTeacher:
    def __init__(self):
        names = {tg.action_name(i): i for i in range(tg.N_ACTIONS)}
        self.freeze, self.refresh = names["Freeze"], names["Refresh"]
        self.counts = Counter()

    def shorten(self, arena, slots, seeds, actions, masks, choose):
        candidates = []
        for row in np.flatnonzero((actions == self.freeze) & masks[:, self.refresh].astype(bool)):
            slot = int(slots[row])
            seat = seeds[slot] % 8
            saved = arena.state_json(slot)
            long_route = tg.Game.from_json(saved)
            long_route.step(seat, self.freeze)
            legal = np.frombuffer(long_route.legal_mask(seat), "u1")
            if not legal[self.refresh]:
                continue
            floats, cards = long_route.observe(seat)
            candidates.append((row, seat, saved, long_route,
                               (np.frombuffer(floats, "<f4"), np.frombuffer(cards, "<i4"), legal)))
        if not candidates:
            return
        batch = [np.stack(values) for values in zip(*(c[-1] for c in candidates), strict=True)]
        predictions = choose(*batch)
        self.counts["lookaheads"] += len(predictions)
        for (row, seat, saved, long_route, _), prediction in zip(candidates, predictions, strict=True):
            if prediction != self.refresh:
                continue
            short_route = tg.Game.from_json(saved)
            long_route.step(seat, self.refresh)
            short_route.step(seat, self.refresh)
            self.counts["planned_freeze_refresh"] += 1
            if equal_after_refresh(long_route, short_route, seat):
                actions[row] = self.refresh
                self.counts["verified_shortcuts"] += 1
