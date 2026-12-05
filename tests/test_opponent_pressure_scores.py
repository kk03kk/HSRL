from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/high_pressure"))
from score_opponent_pressure import compare, forecast, score


def test_weighted_score_matches_pairwise_distances():
    values = np.array([71, 5, 71, 30])
    weights = np.array([.2, .4, .1, .3])
    log = np.log1p(values)
    reference = (weights @ np.abs(log - np.log1p(24))
                 - .5 * weights @ np.abs(log[:, None] - log[None, :]) @ weights)
    assert score(forecast(values, weights), 24) == pytest.approx(reference)
    assert score(forecast([24]), 24) == pytest.approx(0)
    with pytest.raises(ValueError, match="Repeated original game"):
        compare([{"origin": "x"}], [{"origin": "x"}], {})
