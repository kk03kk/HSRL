import hashlib

import numpy as np
import pytest

from tools.high_pressure.direct_v2 import paired_progress as metrics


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
