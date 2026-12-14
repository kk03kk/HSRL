import gzip
import json

from tools.high_pressure.direct_v2.upgrade_outcomes import breakdown


def test_timing_and_retention_are_distinct(tmp_path):
    catalog = [
        {"name_zh": "硬锤英雄", "tier": 4},
        {"name_zh": "五本", "tier": 5},
    ]
    rows = {}
    with gzip.open(tmp_path / "boards.jsonl.gz", "wt", encoding="utf-8") as stream:
        for seed in range(3000):
            rank = 1 if seed < 5 else 8
            turn = [10, 11, 10, 8, None][seed] if seed < 5 else None
            cards = [0, 1] if seed in (1, 2) else [1]
            rows[seed] = {
                "rank": rank,
                "seat": seed % 8,
                "lobby": 16 if 0 in cards else 1,
                "rounds": [{"turn": turn, "tier": 5}] if turn else [],
                "terminal": {"board": [{"card": i} for i in cards]},
            }
            label = "终局快照待核" if seed == 3 else "组合"
            print(json.dumps({"seed": seed, "rank": rank, "comp": label}), file=stream)
    result = breakdown(rows, tmp_path, catalog, 3)
    counts = result["groups"]["all"]
    assert counts["early_wins"] == 3
    assert counts["late_hammer_wins"] == 1
    assert counts["high_hammer_wins"] == 2
    assert counts["low_wins"] == counts["invalid_wins"] == 1
    assert counts["low_tail"] == 2995
    assert result["early_retained_winners"] == {"组合": 1}
    assert result["groups"]["mech"]["early_retained_wins"] == 0


def test_six_requires_both_tavern_and_retained_minion(tmp_path):
    catalog = [
        {"name_zh": "硬锤英雄", "tier": 4},
        {"name_zh": "五本", "tier": 5},
        {"name_zh": "六本", "tier": 6},
    ]
    # First Tier 5 turn, last tier, terminal cards and rank.
    paths = [
        (9, 6, [2], 1),
        (11, 6, [2], 1),
        (9, 5, [2], 1),
        (9, 6, [1], 1),
        (9, 6, [0, 2], 1),
        (9, 6, [2], 1),  # Invalid terminal snapshot.
        (9, 6, [2], 2),
    ]
    rows = {}
    with gzip.open(tmp_path / "boards.jsonl.gz", "wt", encoding="utf-8") as stream:
        for seed in range(3000):
            turn, tier, cards, rank = paths[seed] if seed < len(paths) else (11, 5, [1], 7)
            rows[seed] = {
                "rank": rank,
                "seat": seed % 8,
                "lobby": 16 if 0 in cards else 1,
                "rounds": [{"turn": turn, "tier": 5}, {"turn": 12, "tier": tier}],
                "terminal": {"board": [{"card": i} for i in cards]},
            }
            label = "终局快照待核" if seed == 5 else "组合"
            print(json.dumps({"seed": seed, "rank": rank, "comp": label}), file=stream)
    groups = breakdown(rows, tmp_path, catalog, 5)["groups"]
    counts = groups["all"]
    assert counts["six"] == 6
    assert counts["six_wins"] == 5
    assert counts["six_no_hammer_wins"] == 3
    assert counts["six_invalid_wins"] == groups["mech"]["six_hammer_wins"] == 1
    assert counts["six_retained"] == 3
    assert counts["six_retained_wins"] == groups["other"]["six_retained_wins"] == 2
    assert counts["early_six_retained_wins"] == 1
