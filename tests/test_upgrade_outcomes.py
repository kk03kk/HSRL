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
