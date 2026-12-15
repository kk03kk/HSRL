"""Opt-in 48692 first-free-T3 preference head. No changes to PPO or legal actions."""

import numpy as np


POLICY = "7de8bb1997f50604d9d9e55d681f20a7c6f7e0d818e4a6a1198da82ed2b75ced"
CATALOG = "fc3f5bd5f6490d0ddeec35f4744e4d59b56ceabc973630b6b882047e2320ab9a"
TEMPERATURE = 3.0
ROLL = 1
BUY = 8


def opportunity(row, conjurer, minions):
    """One row per game, captured before the first End-legal T3 action.

    Shop entries are [one-based card, attack, health, gold, costs_health, ...].
    The supplied logits must contain legal actions only. No trajectory features.
    """
    if (row["t"], row["tier"], row["g"], row["price"], row["free"]) != (3, 2, 5, 1, True):
        return None
    scores = {int(k): v for k, v in row["logits"].items()}
    if (0 not in scores or max(scores, key=scores.get) != ROLL
            or any(row["hand"]) or sum(map(bool, row["board"])) > 5
            or any(u and u[0] == conjurer for u in row["board"])):
        return None
    offers = {BUY + i: u for i, u in enumerate(row["shop"]) if u}
    spells = [u for u in offers.values() if u[0] not in minions]
    if (len(offers) != 5 or len(spells) != 1 or spells[0][3] not in (1, 3)
            or any(u[4] for u in offers.values())
            or any(u[0] in minions and u[3] != 3 for u in offers.values())):
        return None
    legal = [k for k, u in offers.items() if u[0] == conjurer and k in scores]
    if not legal:
        return None
    buy = max(legal, key=scores.get)
    rest = [u for k, u in offers.items() if k != buy and u[0] in minions]
    attack = max(u[1] for u in rest)
    health = min(u[2] for u in rest if u[1] == attack)
    x = [1., attack - 3, health - 3, int(spells[0][3] == 1),
         int(4 in scores or 5 in scores), (scores[ROLL] - scores[buy]) / 30 - 1]
    return buy, np.asarray(x, dtype=float)


def fit(examples):
    """Ridge regression of pair log odds. Four prior votes for buy, one for roll.

    One extra vote per paired replay goes to the side losing less life including
    armor by T4. A draw splits the vote. This is a preference, not a win forecast.
    """
    features, delta = zip(*examples, strict=True)
    x = np.stack(features)
    share = (4.5 + .5 * np.sign(delta)) / 6
    target = np.log(share / (1 - share))
    penalty = np.diag([0.] + [4.] * (x.shape[1] - 1))
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ target)
    return dict(policy=POLICY, catalog=CATALOG, temperature=TEMPERATURE,
                weights=weights.tolist(), examples=len(x))


class Preference:
    def __init__(self, model, *, policy_sha, catalog_sha, table):
        if (model["policy"] != policy_sha or policy_sha != POLICY
                or model["catalog"] != catalog_sha or catalog_sha != CATALOG
                or model["temperature"] != TEMPERATURE):
            raise ValueError("incompatible parent, card catalog or temperature")
        # Use the raw card ID, not the normalised ID shared with the golden.
        self.conjurer, = [i for i, d in enumerate(table) if d and d["id"] == "BG36_354"]
        self.minions = {i for i, d in enumerate(table) if d and d["kind"] == "minion"}
        self.weights = np.asarray(model["weights"], dtype=float)
        if self.weights.shape != (6,) or not np.isfinite(self.weights).all():
            raise ValueError("invalid head")

    def apply(self, row, *, first_free):
        """Return legal logits, preserving keys, unrelated scores and pair mass at T=3."""
        raw = row["logits"]
        pair = opportunity(row, self.conjurer, self.minions) if first_free else None
        if pair is None:
            return raw
        buy, x = pair
        keys = {int(k): k for k in raw}
        a, b = keys[buy], keys[ROLL]
        t = TEMPERATURE
        odds = np.clip(x @ self.weights, -np.log(5.), np.log(5.))
        mass = np.logaddexp(raw[a] / t, raw[b] / t)
        high = float(t * (mass - np.logaddexp(0., -odds)))
        low = float(t * (mass - np.logaddexp(0., odds)))
        if high <= max(value for k, value in raw.items() if k not in (a, b)) or high <= low:
            return raw  # avoid promoting a third action or weakening the existing preference
        return {**raw, a: high, b: low}
