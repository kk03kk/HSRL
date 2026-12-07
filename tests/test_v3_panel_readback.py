import gzip
import json
from pathlib import Path

import pytest


def test_readback_detects_wrong_model_missing_row_and_wrong_seat(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/high_pressure"))
    from check_v3_panel import placements

    path = tmp_path / "candidate-0.json.gz"
    row = dict(seed=8, seat=0, lobby=31, rank=8)

    def write(model, rows):
        with gzip.open(path, "wt", encoding="utf8") as out:
            json.dump(dict(policy_sha256=model, rows=rows), out)

    def read():
        return placements(tmp_path, [8], {"policy_sha256": "chosen"}, 1)

    write("chosen", [row])
    assert read() == [(8, 0, 31, 8)]
    write("old", [row])
    with pytest.raises(ValueError, match="Wrong evaluation inputs"):
        read()
    write("chosen", [])
    with pytest.raises(ValueError):
        read()
    write("chosen", [dict(row, seat=1)])
    with pytest.raises(ValueError, match="Invalid placement"):
        read()
