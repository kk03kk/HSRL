import gzip
import json

import pytest

from tools.hsrl_score.paired_lobby import compare, hero_transitions, installed_specialists, load_panel


def test_grouping_and_survivors():
    rows = {i: dict(seat=i, lobby=mask, rank=5, rounds=[])
            for i, mask in enumerate([31, 31, 47, 47, 109, 109])}
    better = {i: dict(row, rank=4) for i, row in rows.items()}
    better[2]["rounds"] = [dict(turn=10, tier=5, attack=1, health=2)]
    groups = compare(rows, better)
    assert groups["all"]["ci95"] == [1, 1]
    assert groups["other"]["after"][10]["n"] == 1
    assert groups["demon_no_mech"]["after"]["n"] == groups["neither"]["after"]["n"] == 2
    better[1]["seat"] = 0
    with pytest.raises(ValueError, match="Seat"):
        compare(rows, better)


def test_duplicate_seed(tmp_path):
    with gzip.open(tmp_path / "candidate-0.json.gz", "wt") as f:
        json.dump(dict(policy_sha256="p", engine="e", bank="b", seed_manifest="s",
                       precision="f", rows=[dict(seed=1, rank=1)] * 2), f)
    with pytest.raises(ValueError, match="Duplicate"):
        load_panel(tmp_path)


def test_specialist_source_turn():
    turns = {"10": dict(provenance=[dict(seed=1, family="undead")])}
    board = dict(turn=11, source_turn=10, donor=1, seat=3)
    rows = {mask: dict(lobby=mask, warband=dict(installed=[board])) for mask in (31, 271)}
    counts = installed_specialists(rows, dict(splits=dict(holdout=dict(turns=turns))))
    assert counts[11] == {"outside": 1, "total": 2, "undead": 2}


def test_hero_comparison_stays_within_seat():
    frames = [dict(turn=t, seat=s, hero=h) for t, s, h in
              [(2, 1, 8), (2, 2, 3), (3, 1, 3), (3, 2, 3), (5, 2, 4)]]
    assert hero_transitions({0: dict(warband=dict(installed=frames))}) == {
        3: {"pairs": 2, "changed": 1}
    }
