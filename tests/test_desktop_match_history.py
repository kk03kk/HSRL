import gzip
import json
from threading import Event

from desktop.match_history import matches, round_details


def test_only_stable_unique_terminal_placements_are_ranked(tmp_path):
    def record(batch, **result):
        folder = tmp_path / batch / "match-0001"
        folder.mkdir(parents=True)
        (folder / "session.json").write_text(json.dumps(dict(mode="input", started_at=20, policy_id="A",
                                                              checkpoint_sha256="ok")))
        if result:
            (folder / "result.json").write_text(json.dumps(dict(terminal=True, placement="1", **result)))
    record("01", game_id="same", placement_source="stable")
    record("02", game_id="same", placement_source="timeout")
    record("03", game_id="other", placement_source="timeout")
    record("04", game_id="other2", placement_source="stable", model_sha256="different")
    record("05")
    history = matches(tmp_path)
    assert len(history) == 4 and [r.placement for r in history if r.placement] == [1]
    assert sum(r.terminal for r in history) == 2


def test_acceptance_needs_a_bound_model_and_survives_duplicate_sessions(tmp_path):
    for batch, game, passed, model in [
        ("01", "same", True, "sha"), ("02", "same", False, "sha"),
        ("03", "missing", None, "sha"), ("04", "failed", False, "sha"),
        ("05", "anonymous", True, None),
    ]:
        folder = tmp_path / batch / "match-0001"
        folder.mkdir(parents=True)
        (folder / "session.json").write_text(json.dumps(dict(mode="input", started_at=20, checkpoint_sha256="sha")))
        (folder / "result.json").write_text(json.dumps(dict(terminal=True, game_id=game, placement="5",
                                                              placement_source="stable", model_sha256=model)))
        if passed is not None:
            (folder / "acceptance.json").write_text(json.dumps(dict(passed=passed)))
    assert {row.game_id: row.accepted for row in matches(tmp_path)} == {
        "same": True, "missing": None, "failed": False, "anonymous": None,
    }


def test_round_evidence_preserves_unknown_outcomes_and_armor_damage(tmp_path):
    folder = tmp_path / "batch/match-0001"
    folder.mkdir(parents=True)
    (folder / "session.json").write_text('{"mode":"input","started_at":20,"policy_id":"A"}')
    (folder / "events.jsonl").write_text('{"event":"combat_damage","from_turn":2,"to_turn":3,"health":[30,30]}\n')
    with gzip.open(folder / "decisions-full.jsonl.gz", "wt") as stream:
        for turn, flags, estimates, damage in [(2, {"won_last": 1}, {"global.won_last": 1}, None),
                                                (3, {"lost_last": 1}, {}, 5)]:
            snap = dict(client=dict(turn=turn), view={"global": flags}, approximation=dict(fields=estimates),
                        previous_combat_damage_taken=damage)
            stream.write(json.dumps(dict(event="decision", snapshot=snap), separators=(",", ":")) + "\n")
    match, = matches(tmp_path)
    rows = round_details(match, Event())
    assert rows[1].get("outcome") is None
    assert rows[2] == {"hp_change": 0, "outcome": "负", "damage": 5}
