import pytest

from tools.nus.schedule_audit import recipe_fields, scheduled_jobs, stamp, successor_paths, timeline


def test_dependency_wait_is_not_added_to_active_training():
    start, end = map(stamp, ["2026-12-16T23:55:00", "2026-12-17T00:05:00"])
    jobs = {"first": {"job": 1, "key": "train"}, "next": {"job": 2, "key": "train"}}
    lines = [
        "1|D2first|2026-12-16T22:00:00|2026-12-16T22:00:00|2026-12-16T22:00:01|2026-12-17T00:00:00|COMPLETED|gpu",
        "2|D2next|2026-12-16T23:56:00|2026-12-17T00:00:00|2026-12-17T00:00:03|Unknown|RUNNING|gpu",
    ]
    assert timeline(lines, start, end, jobs)["seconds"] == {"train": 597, "queue": 3}


def test_failed_smoke_and_pending_estimate():
    start, end = map(stamp, ["2026-12-16T10:00:00", "2026-12-16T10:10:00"])
    lines = [
        "3|D2smokeA|2026-12-16T10:01:00|2026-12-16T10:01:05|2026-12-16T10:01:15|2026-12-16T10:02:00|FAILED|gpu",
        "4|D2new|2026-12-16T10:03:00|2026-12-16T10:03:10|2026-12-16T10:07:00|Unknown|PENDING|gpu",
        "5|D2eval|2026-12-16T10:00:00|2026-12-16T10:00:00|2026-12-16T10:00:01|Unknown|RUNNING|normal",
    ]
    assert timeline(lines, start, end, {})["seconds"] == {
        "smoke": 45, "queue": 420, "not_eligible": 15, "no_job": 120,
    }


def test_parent_change_alone_does_not_change_recipe():
    training = dict(lobby_course={"size": 10}, train_pool_fraction=1, policy_mode="policy",
                    stop_at_focal_placement=True, kl_anchor=dict(coef=.02, policy="a"))
    recipe = dict(parent_iteration=1, next_game_seed=2, temperature=3)
    baseline = recipe_fields(recipe, {"training": training}, {})
    training["kl_anchor"]["policy"] = "b"
    recipe.update(parent_iteration=2, next_game_seed=3)
    assert recipe_fields(recipe, {"training": training}, {}) == baseline
    training["kl_anchor"]["coef"] = 0
    assert recipe_fields(recipe, {"training": training}, {}) != baseline
    training["kl_anchor"]["coef"] = .02
    training["curriculum"] = dict(panel="new", bridge="mixed")
    assert recipe_fields(recipe, {"training": training}, {}) != baseline


def test_independent_training_is_visible_and_does_not_change_main_registry():
    learning = {"prep": {"job": 2}, "smoke": {"job": 3, "key": "smoke"},
                "course": {"job": 4, "key": "train"}}
    cfg = {"jobs": {"main": {"job": 1, "key": "train"}}, "school17": {"jobs": learning}}
    assert set(scheduled_jobs(cfg)) == {"main", "smoke", "course"}
    assert set(cfg["jobs"]) == {"main"}
    learning["course"]["job"] = 1
    with pytest.raises(ValueError, match="Duplicate"):
        scheduled_jobs(cfg)


def test_successor_through_smoke_requires_both_live_edges():
    jobs = {"run": {"job": 1, "key": "train"}, "probe": {"job": 2, "key": "smoke"},
            "other": {"job": 3, "key": "train", "verified_smoke": "probe"},
            "direct": {"job": 4, "key": "train"}}
    gpu = [
        ["1", "D2run", "RUNNING", "(null)", "node", "gpu"],
        ["2", "D2probe", "PENDING", "afterok:1(unfulfilled)", "(Dependency)", "gpu"],
        ["3", "D2other", "PENDING", "afterok:2(unfulfilled)", "(Dependency)", "gpu"],
        ["4", "D2direct", "PENDING", "afterok:1(unfulfilled)", "(Dependency)", "gpu"],
    ]
    assert successor_paths(gpu, jobs) == {"1": [["2", "3"], ["4"]]}
    assert successor_paths(gpu[:2], jobs) == {"1": []}
    for index in (1, 2):
        gpu[index][4] = "(JobHeldUser)"
        assert successor_paths(gpu, jobs) == {"1": [["4"]]}
        gpu[index][4] = "(Dependency)"
    gpu[2][3] = "afterok:21(unfulfilled)"
    assert successor_paths(gpu, jobs) == {"1": [["4"]]}
