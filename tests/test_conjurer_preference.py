import math

import numpy as np
import pytest

from tools.hsrl_score.conjurer_preference import CATALOG, POLICY, Preference, fit


TABLE = [None, {"id": "BG36_354", "kind": "minion"},
         {"id": "BG36_354_G", "kind": "minion"}, {"id": "other", "kind": "minion"},
         {"id": "apple", "kind": "tavern_spell"}]


def model():
    return fit([(np.array([1, 0, 0, 1, 0, 0]), d) for d in [4, 0, 2, -1]])


@pytest.fixture
def head():
    return Preference(model(), policy_sha=POLICY, catalog_sha=CATALOG, table=TABLE)


@pytest.fixture
def row():
    return dict(t=3, tier=2, g=5, price=1, free=True, hand=[[]], board=[[3]],
                shop=[[1, 3, 4, 3, False], [3, 2, 4, 3, False], [3, 3, 3, 3, False],
                      [3, 3, 2, 3, False], [4, 0, 0, 1, False]],
                logits={0: -15., 1: 8., 8: -22., 9: -4., 10: -20., 11: -13., 12: -3.})


@pytest.mark.parametrize("spell_cost", [1, 3])
def test_soft_pair_preserves_other_actions(head, row, spell_cost):
    row["shop"][4][3] = spell_cost
    raw = row["logits"]
    result = head.apply(row, first_free=True)
    assert raw[1] == 8. and raw[8] == -22.
    assert max(result, key=result.get) == 8
    assert {k for k in raw if raw[k] != result[k]} == {1, 8}
    assert 1 < math.exp((result[8] - result[1]) / 3) <= 5.000001
    assert sum(math.exp(x / 3) for x in raw.values()) == pytest.approx(
        sum(math.exp(x / 3) for x in result.values()))


@pytest.mark.parametrize("change", [
    {"t": 4}, {"g": 4}, {"tier": 3}, {"price": 0}, {"free": False},
    {"hand": [[4]]}, {"board": [[3]] * 6}, {"board": [[1]]},
])
def test_other_contexts_unchanged(head, row, change):
    assert head.apply({**row, **change}, first_free=True) is row["logits"]


def test_guard_competing_lines(head, row):
    assert head.apply(row, first_free=False) is row["logits"]
    for action in [3, 4, 9, 12, 16]:
        competing = {**row["logits"], action: 9.}
        assert head.apply({**row, "logits": competing}, first_free=True) is competing
    row["logits"][9] = 7.99
    assert head.apply(row, first_free=True) is row["logits"]
    del row["logits"][8]
    assert head.apply(row, first_free=True) is row["logits"]


@pytest.mark.parametrize("slot,field,value", [(4, 3, 2), (4, 4, True), (0, 3, 2), (0, 0, 2)])
def test_other_shops(head, row, slot, field, value):
    row["shop"][slot][field] = value
    assert head.apply(row, first_free=True) is row["logits"]


def test_bound_parent():
    with pytest.raises(ValueError):
        Preference(model(), policy_sha="other", catalog_sha=CATALOG, table=TABLE)


def test_replayed_json_and_two_conjurers(head, row):
    row["shop"][1][0] = 1
    row["logits"] = {str(k): v for k, v in row["logits"].items()}
    result = head.apply(row, first_free=True)
    assert max(result, key=result.get) == "9"
    assert result["8"] == row["logits"]["8"]
