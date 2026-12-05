import sys
from pathlib import Path

import pytest


def test_ppo_time_budget_accounts_for_wrapper_startup(monkeypatch):
    pytest.importorskip("taverngym")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/hsrl_score"))
    from train import segment_seconds

    deadline = 1_800_000_000
    assert segment_seconds(10_800, deadline, deadline - 120.9) == 60
    assert segment_seconds(30, deadline, deadline - 120.9) == 30
    assert segment_seconds(90, None, deadline) == 90
    assert segment_seconds(None, None, deadline) is None
    with pytest.raises(ValueError, match="Insufficient scheduler time"):
        segment_seconds(30, deadline, deadline - 60.9)
