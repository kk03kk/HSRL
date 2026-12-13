"""Local receipt checks without a cluster or an active client."""
import json

import pytest

from tools.nus.research_cycle import digest, inspect_iteration, panel, trace_probe


def test_trace_replay_checks_old_and_new(tmp_path):
    frozen = tmp_path / "frozen.sha256"
    frozen.write_text("manifest")
    spec = dict(root=".", baseline="a", candidate="b", decisions=2, inputs_sha256=digest(frozen))
    (tmp_path / "prior.json").write_text(json.dumps({"a": {"actions": [1, 3]}}))
    candidate = dict(a=dict(actions=[1, 3]), b=dict(actions=[1, 0]), policy_sha256="new")
    output = tmp_path / "new.json"
    output.write_text(json.dumps(candidate))
    assert trace_probe(tmp_path, spec, candidate) == {"n": 2, "changed": 1}
    with pytest.raises(ValueError):
        trace_probe(tmp_path, spec, {"policy_sha256": "other"})
    candidate["a"]["actions"][1] = 0
    output.write_text(json.dumps(candidate))
    with pytest.raises(ValueError):
        trace_probe(tmp_path, spec, candidate)


def test_lobby_evidence():
    from tools.live_trial import lobby_ok
    rows = [{"text": "酒馆战棋", "confidence": .99, "point": [.4, .08]},
            {"text": "开始", "confidence": .99, "point": [.8, .8]}]
    assert lobby_ok(rows)
    assert not lobby_ok(rows[:1])
    assert not lobby_ok(rows + [dict(rows[1], text="双人")])
    assert not lobby_ok(rows + [dict(rows[1], text="匹配中")])
    assert not lobby_ok([rows[0], dict(rows[1], confidence=.5)])


def test_optimization_and_seed_chain():
    cfg = dict(parent_iteration=9, next_game_seed="100")
    row = dict(iteration=11, sampling=dict(seed_range=[356, 612], terminal_events=256, decisions=1234,
               combat_cutoff_replacements=[], turn_limit_replacements=[]),
               optimization=dict(stop="all_minibatches", updated_decisions=1234,
                                 before={"kl": 0.0}, after={"kl": 0.002}))
    assert inspect_iteration(row, cfg)["decisions"] == 1234
    row["optimization"]["after"]["kl"] = float("nan")
    with pytest.raises(ValueError):
        inspect_iteration(row, cfg)
    row["optimization"]["after"]["kl"] = .002
    row["sampling"]["seed_range"][0] -= 1
    with pytest.raises(ValueError):
        inspect_iteration(row, cfg)


def test_panel_fails_closed_on_swapped_models(tmp_path):
    def save(name, data):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    ranks = [1] * 8
    row = dict(n=8, ranks=ranks)
    save("paired.json", list(range(8)))
    save("replacements.json", [])
    save("comparison.json", {"all": {"before": row, "after": row}})
    save("stats.json", {k: {"all": row} for k in "ab"})
    for k in "ab":
        save(k + "/final-comps/summary.json", dict(iteration=2, policy_sha256=k,
             ranks=ranks, bank_sha256="holdout", seed_manifest=digest(tmp_path / "paired.json")))
    spec = dict(n=8, reference=2, reference_sha256="a")
    candidate = dict(iteration=2, policy_sha256="b")
    assert panel(tmp_path, spec, candidate, "holdout")["b"] == ranks
    with pytest.raises(ValueError):
        panel(tmp_path, spec, candidate, "train")
    with pytest.raises(ValueError):
        panel(tmp_path, spec, dict(candidate, policy_sha256="a"), "holdout")
    save("paired.json", [1] * 8)
    with pytest.raises(ValueError):
        panel(tmp_path, spec, candidate, "holdout")
