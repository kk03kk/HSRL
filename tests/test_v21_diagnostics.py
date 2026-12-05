from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/high_pressure"))
from compare_percentile_curve import summarize
from score_v21_audit import paired


def test_first_final_and_actual_rematch_are_distinct():
    boards = [{"turn": t, "seat": seat, "power": 10*t} for t, seat in [(1, 1), (1, 2), (2, 2), (3, 2)]]
    fights = [{"turn": t, "opponent": seat, "outcome": "win"} for t, seat in [(1, 1), (2, 2), (3, 2)]]
    result = summarize({5: {"rank": 1, "budget_turns": 0,
                            "warband": {"installed": boards, "focal_combats": fights}}}, [10]*8)
    assert result["finals"]["comparable_encounters"] == 2
    assert result["finals"]["consecutive_focal_rematches"] == 1


def test_paired_score_rejects_seat_substitution():
    left = {1: {"seat": 1, "lobby": 31, "rank": 1}}
    with pytest.raises(ValueError, match="seat or lobby"):
        paired(left, {1: dict(left[1], seat=2)})
