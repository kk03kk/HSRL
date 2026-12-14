import pytest

from tools.high_pressure.direct_v2.history_board import gain_ci, measure, shared


def test_seed_intersection_drops_replacements_and_checks_seats():
    base = {s: {"seat": s % 8, "lobby": 31, "rank": 2} for s in (1, 2, 3)}
    new = {s: base[s].copy() for s in (1, 2)}
    new[11] = base[3]
    assert shared(base, [base, new], [1, 2, 3]) == [1, 2]
    new[2]["seat"] = 4
    with pytest.raises(ValueError):
        shared(base, [base, new], [1, 2, 3])


def test_rank_sign_and_cluster_interval():
    base = {s: {"rank": 4, "lobby": s // 2} for s in range(4)}
    new = {s: {"rank": 2 if s < 2 else 4} for s in base}
    assert gain_ci(base, new, list(base)) == [1.0, -0.96, 2.96]


def test_late_hammer_win_and_early_core_win():
    cards = [{"name_zh": "硬锤英雄", "tier": 4}, {"name_zh": "核心", "tier": 5}]
    row = {
        "rank": 1,
        "lobby": 31,
        "seat": 0,
        "rounds": [{"tier": 6, "turn": 11}],
        "terminal": {"board": [{"card": 0}, {"card": 1}]},
    }
    board = {"comp": "机械", "evidence": {"grade": 3}}
    a = measure(row, board, cards)
    assert a["six_win"] and a["hammer_win"] and not a["early_win"]
    row["rounds"][0]["turn"] = 10
    assert not measure(row, board, cards)["retained_win"]
    row["terminal"]["board"].pop(0)
    b = measure(row, board, cards)
    assert b["retained_win"] and b["combo_win"] and b["early_win"]
    board["comp"] = "终局快照待核"
    assert not measure(row, board, cards)["retained_win"]
