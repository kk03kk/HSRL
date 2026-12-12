import json
from pathlib import Path

import pytest
import taverngym

SOURCE = Path(__file__).resolve().parents[1]

def test_versions_match_card_data():
    rules = taverngym.server_rules_version()
    filename, client = {
        "37.0.3": ("cards.json", "37.0.2.256589"),
        "37.2-hsrl": ("cards-37.2.json", "37.2.0.258741"),
        "37.2.2-hsrl": ("cards-37.2.json", "37.2.2"),
    }[rules]
    card_data = SOURCE / "crates" / "taverngym" / "data" / filename
    meta = json.loads(card_data.read_text(encoding="utf-8"))["meta"]
    assert taverngym.game_version() == meta["client_version"] == client
    assert rules == meta["server_patch"]
    assert taverngym.version()


def test_the_extension_records_the_sources_it_was_built_from():
    # The card data does not change when the engine's code does: the source hash tells a
    # stale binary from a current one.
    info = taverngym.build_info()
    assert info["file"] and info["profile"] in ("release", "debug")
    assert len(info["source_hash"]) == 16
    # Built from this checkout before the tests run.
    assert info["source_hash"] == taverngym.source_hash(SOURCE)
    assert taverngym.build_is_current(SOURCE) is True
    # A copied python/ tree has no sources to compare with.
    assert taverngym.source_hash("/nonexistent") is None
    assert taverngym.build_is_current("/nonexistent") is None


@pytest.mark.skipif(taverngym.server_rules_version() != "37.0.3", reason="37.0.3 live fixture")
def test_runtime_card_data_matches_real_hotfix_observations():
    fixtures = SOURCE / "crates" / "taverngym" / "tests" / "fixtures"
    evidence = json.loads((fixtures / "live_3703_hotfix.json").read_text(encoding="utf-8"))
    assert taverngym.server_rules_version() == evidence["server_patch_window"]
    catalog = {card["id"]: card for card in json.loads(taverngym.catalog_json())}
    for case in evidence["observations"]:
        assert catalog[case["id"]][case["field"]] == case["value"], case
