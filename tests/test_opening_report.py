import pytest

from tools.high_pressure.direct_v2.opening_report import contrast, pairs, metrics


def sample():
    return dict(keys=[10, 11, 12], cuts=[13],
                base={str(i): dict(lobby=1, rank=3) for i in [10, 11, 12]},
                changes={"11": dict(lobby=1, rank=2)},
                checked={"11": dict(q=8, t=3, pre=[1]), "12": dict(q=1, t=4, pre=[1])})


def test_reuse_unaffected_and_abstained():
    rows, cut = pairs([sample()], [10, 11, 12, 13])
    assert cut == 1 and len(rows) == 3
    assert [a["rank"] - b["rank"] for a, b, _ in rows] == [0, 1, 0]
    assert rows[2][2]["q"] == 1
    assert metrics([])


@pytest.mark.parametrize("change", ["missing", "extra", "duplicate", "overlap", "lobby", "turn", "rank"])
def test_invalid_pair_is_not_a_tie(change):
    x = sample()
    if change == "missing":
        x["changes"].clear()
    elif change == "extra":
        x["changes"]["12"] = x["changes"]["11"]
    elif change == "duplicate":
        x["keys"].append(11)
    elif change == "overlap":
        x["cuts"].append(12)
    elif change == "lobby":
        x["changes"]["11"]["lobby"] = 2
    elif change == "turn":
        x["checked"]["11"]["t"] = 6
    else:
        x["base"]["11"]["rank"] = 0
    with pytest.raises(ValueError):
        pairs([x], [10, 11, 12, 13])


def test_interval_uses_lobby_clusters():
    assert contrast([1, 2], [2, 2], [1, 1]) == (0.5, None)
    assert contrast([1, 2], [2, 2], [1, 2]) == pytest.approx((.5, .98))
    assert contrast([1, 2] * 2, [2, 2] * 2, [1, 2] * 2) == pytest.approx((.5, .98))
    with pytest.raises(ValueError):
        contrast([1], [], [1])
