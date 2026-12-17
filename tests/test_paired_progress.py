import hashlib
import json

import numpy as np
import pytest

from tools.high_pressure.direct_v2 import paired_progress as metrics


def test_high_names_requires_matching_catalog_and_unambiguous_high_tier():
    data = json.dumps({"cards": [
        dict(kind="minion", normal=normal, tier=tier, name_zh=name)
        for name, tier, normal in [("core", 5, ""), ("core", 0, "base"),
                                  ("ambiguous", 4, ""), ("ambiguous", 6, ""),
                                  ("higher", 7, ""), ("six", 6, "")]
    ]}).encode()
    assert metrics.high_names(data, "other") is None
    assert metrics.high_names(data, hashlib.sha256(data).hexdigest()) == {"core", "six"}


def test_high_core_requires_visible_combination_and_early_tier_for_last_two():
    row = dict(comp="test", rank=1, evidence=dict(grade=2, core=["core"], support=["other"]),
               board=[["core", True], ["other", False]])
    assert metrics.core_flags(row, None, 9) == ()
    assert metrics.core_flags(row, {"core"}, 10) == (True, True, True, True)
    assert metrics.core_flags(row, {"core"}, 11) == (True, True, False, False)
    assert metrics.core_flags(dict(row, rank=2), {"core"}, 9) == (True, False, True, False)
    assert not any(metrics.core_flags(row, {"other"}, 9))
    assert not any(metrics.core_flags(dict(row, board=[]), {"core"}, 9))
    assert not any(metrics.core_flags(dict(row, comp="终局快照待核"), {"core"}, 9))
    row["evidence"]["grade"] = 1
    assert not any(metrics.core_flags(row, {"core"}, 9))


@pytest.mark.parametrize("end,first,rank,formed,hammer,expected", [
    (9, None, 8, False, False, (0, 0, 0, 0, 0, 0, 0)),
    (12, None, 1, True, True, (1, 0, 0, 1, 0, 0, 0)),
    (13, 13, 1, True, False, (1, 0, 0, 0, 1, 0, 0)),
    (13, 12, 1, True, False, (1, 1, 0, 0, 1, 0, 0)),
    (12, 10, 1, True, False, (1, 1, 1, 0, 0, 1, 1)),
    (12, 10, 1, True, True, (1, 1, 1, 0, 0, 1, 0)),
    (13, 11, 1, False, False, (1, 1, 0, 0, 0, 1, 0)),
    (11, 9, 2, True, False, (0, 1, 0, 0, 0, 0, 0)),
])
def test_champion_paths(end, first, rank, formed, hammer, expected):
    turns = [(t, 5 if first and t >= first else 4, 1, 1) for t in range(1, end + 1)]
    got = metrics.path_flags(rank, turns, formed, hammer)
    assert len(got) == len(metrics.PATH_LABELS)
    assert got == expected
    assert sum(got[3:6]) == (rank == 1)


def test_champion_paths_reject_missing_turns():
    with pytest.raises(ValueError, match="nonconsecutive"):
        metrics.path_flags(1, [(1, 1, 2, 3), (3, 2, 4, 5)], True, False)


def test_cumulative_ranks_decompose_gain_and_keep_pairs():
    a, b = [8, 3, 1, 2], [6, 1, 3, 1]
    net, change, lo, hi = metrics.cumulative_ranks(a, b, [1, 2, 2, 3])
    np.testing.assert_array_equal(net, [1, 0, 0, 0, 0, 1, 1])
    assert change.sum() == np.mean(a) - np.mean(b)
    assert np.all(lo <= change) and np.all(change <= hi)
    # Changes in the second lobby cancel within the cluster.
    assert lo[1] == hi[1] == 0
    # Centered cluster sums for wins are -0.25, -0.50, +0.75.
    expected_se = np.sqrt((.25**2 + .5**2 + .75**2) * 3/2) / 4
    np.testing.assert_allclose(hi[0] - change[0], expected_se * 2.6901, atol=.0001)
    reverse = metrics.cumulative_ranks(b, a, [1, 2, 2, 3])
    np.testing.assert_allclose(reverse[3], -lo)


@pytest.mark.parametrize("a,b,halls", [
    ([], [], []), ([1, 2], [1], [3, 4]), ([1, 2], [2, 3], [3, 3]),
    ([1, 9], [2, 3], [3, 4]), ([1, 2], [0, 3], [3, 4]),
])
def test_invalid_rank_inputs(a, b, halls):
    with pytest.raises(ValueError):
        metrics.cumulative_ranks(a, b, halls)


def test_paired_panel_identity():
    ranks = [2] * 8
    result = dict(bank="bank", seed_sha256="seed", ranks={"b": ranks}, candidate=12, policy="p")
    summary = dict(panel="b", bank_sha256="bank", seed_manifest="seed", ranks=ranks,
                   iteration=12, policy_sha256="p")
    metrics.check_panel(summary, result, "b")
    for key in summary:
        with pytest.raises(ValueError):
            metrics.check_panel({**summary, key: None}, result, "b")


def test_common_only_and_lobby_weights():
    # Common pairs 0,1 share one lobby. Pair 2 is in another lobby.
    draws = np.array([[2, 2, 0, 2], [1, 1, 1, 1], [0, 0, 2, 0]])
    x = np.array([2., 10., 20., np.nan])
    y = np.array([8., 8., 30., 999.])
    assert metrics.power_change(x, y, draws) == "3|10.0|8.0|-2.0 [-1.8, 9.6]"
    assert metrics.power_change(x[:2], y[:2], draws[:2, :2]) == "2|6.0|8.0|+2.0 [2.0, 2.0]"
    assert metrics.power_change(x[3:], y[3:], draws[:, 3:]).startswith("0|")


def test_receipt(tmp_path):
    (tmp_path / "receipts.sha256").write_text(hashlib.sha256(b"abc").hexdigest() + "  panel\n")
    (tmp_path / "panel").write_bytes(b"abc")
    assert metrics.checked(tmp_path, "panel") == b"abc"
    (tmp_path / "panel").write_bytes(b"abcd")
    with pytest.raises(ValueError, match="bad receipt"):
        metrics.checked(tmp_path, "panel")


def test_pool_rejects_duplicate_or_changed_policy(monkeypatch):
    def mock(root, review, name, side):
        return (1, name, "bank"), {int(root): (6, {8: 10}, ())}

    monkeypatch.setattr(metrics, "read_side", lambda root, *args: mock(str(root), *args))
    for extra in [("1", "review", "same"), ("2", "review", "changed")]:
        with pytest.raises(ValueError, match="different models"):
            metrics.report("1", "review", "same", extra)
