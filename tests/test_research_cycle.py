"""Local receipt checks without a cluster or an active client."""
import json

import pytest
from tools.nus import research_cycle

from tools.nus.research_cycle import (
    anchor_weights, check_comps, check_mixed_starts, check_replacements, digest, inspect_iteration, panel, trace_probe,
    check_actor_tiers, check_training_reward, check_lesson_review, lesson_report, route_report, transfer_report,
)


def test_training_bank_pins_variant_without_rebinding_other_jobs():
    variant = dict(train_sha256="new", pool_root="pool", manifest_sha256="manifest")
    spec = dict(train_sha256="old", holdout_sha256="exam", training_variants={"mix": variant})
    job = dict(training_variant="mix", previous_train_sha256="old")
    arena = dict(pool_root="pool", pool_manifest_sha256="manifest")
    recipe = dict(train_bank_sha256="new", previous_train_bank_sha256="old")
    check = research_cycle.training_bank
    assert check(spec, {}, {}, {}) == "old"
    assert check(spec, job, dict(arena=arena), recipe) == "new"
    for key in recipe:
        with pytest.raises(ValueError, match="variant binding"):
            check(spec, job, dict(arena=arena), dict(recipe, **{key: "other"}))
    for key in arena:
        with pytest.raises(ValueError, match="variant binding"):
            check(spec, job, dict(arena=dict(arena, **{key: "other"})), recipe)
    with pytest.raises(ValueError, match="variant binding"):
        check(dict(spec, holdout_sha256="new"), job, dict(arena=arena), recipe)


def test_recommendation_follows_review_not_latest_iteration(tmp_path, monkeypatch):
    monkeypatch.setattr(research_cycle, "ROOT", tmp_path)
    run = tmp_path / "accepted"
    (run / "training").mkdir(parents=True)
    (tmp_path / "report.md").write_text("accepted")
    identity = dict(iteration=4, policy_sha256="policy", checkpoint_sha256="resume")
    spec = dict(root=".", holdout_sha256="neutral-bank",
                champion=dict(run="accepted", review="review", neutral="a", base="b"),
                review=dict(**identity, promotion=True, report="report.md"))
    (run / "endpoint.json").write_text(json.dumps(identity))
    manifest = []
    for name, sha in (("final-policy.pt", "policy"), ("training/latest.pt", "resume")):
        (run / name).write_text("present")
        manifest.append(f"{sha}  {run / name}")
    (run / "verified.sha256").write_text("\n".join(manifest))
    chain = dict(accepted=dict(state="COMPLETED", end=4), latest=dict(state="COMPLETED", end=7))
    for name, bank in (("a", "neutral-bank"), ("b", "base-bank")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "results.json").write_text(json.dumps(
            dict(target=str(run), bank=bank, policy="policy")))
        chain[name] = dict(state="COMPLETED", candidate=4, gain=[.1, .02, .18], wins=[10, 12])
    assert research_cycle.check_champion(spec, chain)["iteration"] == 4
    spec["review"]["promotion"] = False
    with pytest.raises(ValueError, match="champion review"):
        research_cycle.check_champion(spec, chain)
    spec["review"]["promotion"] = True
    spec["champion"]["base"] = "a"
    with pytest.raises(ValueError, match="panel identity"):
        research_cycle.check_champion(spec, chain)
    spec["champion"]["base"] = "b"
    (run / "endpoint.json").write_text(json.dumps(dict(identity, policy_sha256="another")))
    with pytest.raises(ValueError, match="champion identity"):
        research_cycle.check_champion(spec, chain)
    (run / "endpoint.json").write_text(json.dumps(identity))
    (run / "training/latest.pt").unlink()
    with pytest.raises(ValueError, match="champion artifact"):
        research_cycle.check_champion(spec, chain)


def test_chain_reference_rejects_stale_parent_and_changed_starts(tmp_path, monkeypatch):
    monkeypatch.setattr(research_cycle, "ROOT", tmp_path)
    for folder in ("parent", "guides/a", "scores"):
        (tmp_path / folder).mkdir(parents=True)
    ep = tmp_path / "parent/endpoint.json"
    ref = dict(iteration=48692, policy_sha256="reference")
    ep.write_text(json.dumps(ref))
    original = tmp_path / "seeds.json"
    paired = tmp_path / "scores/paired.json"
    original.write_text("[1,2]")
    paired.write_text("[9,2]")
    (tmp_path / "scores/replacements.json").write_text('[["b",1,9]]')
    job = dict(reference="parent", seeds_sha256=digest(original))
    summary = dict(**ref, bank_sha256="bank", ranks=[2]+[0]*7, seed_manifest=digest(paired))
    (tmp_path / "guides/a/summary.json").write_text(json.dumps(summary))
    result = dict(bank="bank", ranks={"a": summary["ranks"]}, seed_sha256=digest(paired))
    research_cycle.check_chain_reference(tmp_path, job, result)
    paired.write_text("[1,2]")
    with pytest.raises(ValueError, match="chain seed manifest"):
        research_cycle.check_chain_reference(tmp_path, job, result)
    ep.write_text(json.dumps(dict(ref, policy_sha256="old")))
    with pytest.raises(ValueError, match="chain reference"):
        research_cycle.check_chain_reference(tmp_path, job, result)


def test_chain_rejects_wrong_dependency_and_stale_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(research_cycle, "ROOT", tmp_path)
    monkeypatch.setattr(research_cycle, "run", lambda *args: "42|PENDING|0:0|0")
    folder = tmp_path / "night" / "segment2"
    (folder / ".jobs").mkdir(parents=True)
    (folder / "frozen.sha256").write_text("template")
    ledger = folder / ".jobs" / "train.job"
    ledger.write_text("42")
    spec = {"root": "night", "jobs": {"segment2": dict(
        job=42, key="train", afterok=[41], frozen_sha256=digest(folder / "frozen.sha256"))}}
    live = {"41": dict(state="RUNNING"),
            "42": dict(state="PENDING", reason="Dependency", dependency="afterok:41(unfulfilled)")}
    assert research_cycle.check_chain(spec, live)["segment2"]["state"] == "PENDING"
    live["42"]["dependency"] = "afterok:411(unfulfilled)"
    with pytest.raises(ValueError, match="missing dependency"):
        research_cycle.check_chain(spec, live)
    ledger.write_text("43")
    with pytest.raises(ValueError, match="ledger"):
        research_cycle.check_chain(spec, live)


def test_smoke_gated_jobs_require_matching_dispatch_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(research_cycle, "ROOT", tmp_path)
    monkeypatch.setattr(research_cycle, "run", lambda *args: "41|COMPLETED|0:0|2")
    parent, child = tmp_path / "launch", tmp_path / "train"
    for number, folder in enumerate((parent, child), 41):
        (folder / ".jobs").mkdir(parents=True)
        (folder / ".jobs" / (folder.name + ".job")).write_text(str(number))
        (folder / "frozen.sha256").write_text(folder.name)
    plan = {"train": dict(key="train", requires=["launch"], frozen_sha256=digest(child / "frozen.sha256"))}
    spec = {"root": ".", "jobs": {"launch": dict(job=41, key="launch", afterok=[],
            frozen_sha256=digest(parent / "frozen.sha256"), planned=plan)}}
    assert list(research_cycle.check_chain(spec, {"41": dict(state="PENDING", reason="Dependency")})) == ["launch"]
    with pytest.raises(ValueError, match="missing launch receipt"):
        research_cycle.check_chain(spec, {})
    path = parent / "jobs.json"
    path.write_text('{"train": "42", "unknown": "43"}')
    with pytest.raises(ValueError, match="launch IDs"):
        research_cycle.check_chain(spec, {})
    path.write_text('{"train": "42"}')
    live = {"42": dict(state="PENDING", reason="Priority")}
    assert research_cycle.check_chain(spec, live)["train"]["job"] == 42
    spec["jobs"]["launch"]["jobs_sha256"] = digest(path)
    assert research_cycle.check_chain(spec, live)["train"]["job"] == 42
    path.write_text('{"train": "43"}')
    with pytest.raises(ValueError, match="launch receipt changed"):
        research_cycle.check_chain(spec, live)
    del spec["jobs"]["launch"]["jobs_sha256"]
    with pytest.raises(ValueError, match="ledger"):
        research_cycle.check_chain(spec, live)


def test_archived_smoke_requires_completed_job_and_frozen_receipt(tmp_path):
    train = tmp_path / "segment"
    smoke = tmp_path / "pilot"
    train.mkdir()
    smoke.mkdir()
    receipt = smoke / "verified.sha256"
    receipt.write_text("verified")
    sha = digest(receipt)
    (train/"mode").write_text("first\n")
    (train/"smoke").write_text(str(smoke))
    (train/"frozen.sha256").write_text(f"{sha}  ../pilot/verified.sha256\n")
    job = dict(key="train", verified_smoke="pilot", archived_smoke_sha256=sha, afterok=[], parent="base")
    jobs = {"pilot": dict(job=10, key="smoke", verified_manifest_sha256=sha, parent="base")}
    history = {"10": ["COMPLETED", "0:0", "243"]}
    check = research_cycle.check_archived_smoke
    check(train, job, jobs, history, {})
    for history_bad, live in [({}, {}), ({"10": ["FAILED", "1:0"]}, {}), (history, {"10": {}})]:
        with pytest.raises(ValueError, match="archived smoke status"):
            check(train, job, jobs, history_bad, live)
    with pytest.raises(ValueError, match="archived smoke status"):
        check(train, dict(job, parent="other"), jobs, history, {})
    with pytest.raises(ValueError, match="archived smoke binding"):
        check(train, dict(job, archived_smoke_sha256="other"), jobs, history, {})
    (train/"frozen.sha256").write_text("")
    with pytest.raises(ValueError, match="archived smoke binding"):
        check(train, job, jobs, history, {})


def test_chain_checks_completed_selection_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(research_cycle, "ROOT", tmp_path)
    monkeypatch.setattr(research_cycle, "run", lambda *args: "51|COMPLETED|0:0|1")
    folder = tmp_path / "night" / "pick"
    (folder / ".jobs").mkdir(parents=True)
    (folder / ".jobs" / "pick.job").write_text("51")
    (folder / "frozen.sha256").write_text("inputs")
    selection = folder / "selected.json"
    selection.write_text('{"stage": 3}')
    (folder / "receipts.sha256").write_text(digest(selection) + "  selected.json\n")
    spec = {"root": "night", "jobs": {"pick": {
        "job": 51, "key": "pick", "afterok": [], "frozen_sha256": digest(folder / "frozen.sha256")}}}
    assert research_cycle.check_chain(spec, {})["pick"]["selected"] == 3
    selection.write_text('{"stage": 4}')
    with pytest.raises(ValueError, match="receipt"):
        research_cycle.check_chain(spec, {})
    monkeypatch.setattr(research_cycle, "run", lambda *args: "51|FAILED|1:0|1")
    with pytest.raises(ValueError, match="FAILED"):
        research_cycle.check_chain(spec, {})


def test_chain_joins_route_counts_to_paired_panel(tmp_path, monkeypatch):
    monkeypatch.setattr(research_cycle, "ROOT", tmp_path)
    monkeypatch.setattr(research_cycle, "run", lambda *args: "51|COMPLETED|0:0|1\n52|COMPLETED|0:0|2")
    root = tmp_path / "night"
    target = tmp_path / "model"
    target.mkdir()
    (target / "endpoint.json").write_text('{"policy_sha256":"model"}')
    panel_data = {
        "target": str(target), "policy": "model", "bank": "neutral", "candidate": 12,
        "all": {"n": 3000, "gain": {"delta": [0, -1, 1]}, "win": {"totals": [60, 65]},
                "high_win": {"totals": [32, 38]}, "early_win": {"totals": [10, 14]}},
    }
    route_data = {
        k: {"iteration": i, "groups": {"all": {
            "early_wins": w, "early_retained_wins": w - 2, "late_hammer_wins": 20}}}
        for k, i, w in [("a", 11, 10), ("b", 12, 14)]
    }
    jobs = {}
    for name, job, key, filename, data in (
        ("prior", 51, "eval", "results.json", panel_data),
        ("detail", 52, "check", "outcomes.json", route_data),
    ):
        folder = root / name
        (folder / ".jobs").mkdir(parents=True)
        (folder / ".jobs" / (key + ".job")).write_text(str(job))
        (folder / "frozen.sha256").write_text("inputs")
        (folder / filename).write_text(json.dumps(data))
        (folder / "receipts.sha256").write_text(f"{digest(folder / filename)}  {filename}\n")
        jobs[name] = {"key": key, "job": job, "frozen_sha256": digest(folder / "frozen.sha256")}
    jobs["prior"].update(bank_sha256="neutral", afterok=[])
    jobs["detail"].update(panel="prior", afterok=[51])
    spec = {"root": "night", "jobs": jobs, "parent_iteration": 11}
    assert research_cycle.check_chain(spec, {})["detail"]["early_retained_wins"] == [8, 12]
    detail = root / "detail" / "outcomes.json"
    route_data["b"]["groups"]["all"]["early_wins"] += 1
    detail.write_text(json.dumps(route_data))
    (detail.parent / "receipts.sha256").write_text(f"{digest(detail)}  outcomes.json\n")
    with pytest.raises(ValueError, match="early wins"):
        research_cycle.check_chain(spec, {})


def test_lesson_review_requires_original_shards_and_whole_origin_exclusion(tmp_path):
    src, dest = tmp_path / "raw", tmp_path / "review"
    src.mkdir()
    dest.mkdir()
    (src / "frozen.sha256").write_text("original")
    receipts = []
    for i in range(8):
        shard = src / f"dev-{i}.json"
        shard.write_text(str(i))
        (dest / shard.name).hardlink_to(shard)
        receipts.append(f"{digest(shard)}  {shard.name}")
    mismatch = dest / "mismatch.json"
    mismatch.write_text('[["ready", 42, 1]]')
    receipts.append(f"{digest(mismatch)}  mismatch.json")
    (dest / "receipts.sha256").write_text("\n".join(receipts))
    jobs = {1: dict(state="COMPLETED"), 2: dict(state="FAILED")}
    spec = dict(root="review", receipts_sha256=digest(dest / "receipts.sha256"),
                recovered_from=dict(root="raw", job=2, afterok=1, inputs_sha256=digest(src / "frozen.sha256")))
    (dest / "summary.json").write_text('{"meta":{"excluded":[42]}}')
    check_lesson_review(tmp_path, spec, jobs, 1)
    (dest / "summary.json").write_text('{"meta":{"excluded":[]}}')
    with pytest.raises(ValueError, match="history exclusions"):
        check_lesson_review(tmp_path, spec, jobs, 1)
    (src / "dev-3.json").write_text("changed")
    with pytest.raises(ValueError, match="recovery shard"):
        check_lesson_review(tmp_path, spec, jobs, 1)


@pytest.mark.parametrize("kind", ["lift14", "link14"])
def test_paired_lesson_checks_parent_splits_and_paid_start(kind):
    spec = dict(kind=kind, conditions=["free", "paid"], origins=2, salts=2, reference_sha256="base")
    end = dict(iteration=6, policy_sha256="policy")
    report = dict(meta=dict(policy="policy", candidate=6, origins=2, excluded=[], salts=2, parent="base"))
    for name in spec["conditions"]:
        for suffix, n in (("", 2), ("_mech", 1), ("_other", 1)):
            group = dict(n=n, rank=dict(gain=[0, 0, 0]))
            if kind == "link14":
                group.update(bought=dict(means=[1, 1] if name == "paid" else [0, .25]),
                             field=dict(means=[.5, .75]), end=dict(means=[.25, .5]), next_end=dict(means=[0, .5]))
            else:
                group["up"] = dict(means=[1, 1])
            for side in ("parent", "candidate"):
                group[side] = dict(ranks=[n, n] + [0] * 6, comp={"x": 2 * n})
            report[name + suffix] = group
    assert lesson_report(report, spec, end)["paid"] == [0, 0, 0]
    with pytest.raises(ValueError, match="parent or exclusions"):
        lesson_report(report, dict(spec, reference_sha256="other"), end)
    if kind == "link14":
        report["free"]["end"]["means"][0] = 1
        with pytest.raises(ValueError, match="link field presence"):
            lesson_report(report, spec, end)
        report["free"]["end"]["means"][0] = .25
        report["paid"]["bought"]["means"][1] = .5
    else:
        report["paid"]["up"]["means"][1] = .5
    with pytest.raises(ValueError, match="paid purchase" if kind == "link14" else "paid upgrade"):
        lesson_report(report, spec, end)
    report["free_mech"]["candidate"]["ranks"] = [0, 2] + [0] * 6
    with pytest.raises(ValueError, match="lobby ranks"):
        lesson_report(report, spec, end)


def test_lesson_checks_origins_and_score_direction():
    spec = dict(origins=3, salts=2)
    end = dict(iteration=5, policy_sha256="policy")
    report = dict(meta=dict(policy="policy", candidate=5, origins=2, excluded=[12], salts=2))
    for name in ("normal", "ready", "hand", "partial"):
        report[name] = dict(parent=dict(ranks=[0, 4] + [0] * 6, comp={"x": 4}),
                            candidate=dict(ranks=[1, 3] + [0] * 6, comp={"x": 4}),
                            rank=dict(gain=[0.25, -0.5, 0.75]))
    assert lesson_report(report, spec, end)["normal"][0] == 0.25
    report["partial"]["rank"]["gain"][0] = -0.25
    with pytest.raises(ValueError, match="lesson rank gain"):
        lesson_report(report, spec, end)
    report["meta"]["excluded"] = [12, 12]
    with pytest.raises(ValueError, match="lesson sample"):
        lesson_report(report, spec, end)


def test_route_report_checks_each_lobby_and_endpoint():
    def group(n):
        return dict(n=3 * n, rank="equal", routes={
            route: dict(before=[n] + [0]*7, after=[0]*7 + [n])
            for route in ("早升", "晚升", "未升")})

    groups = {"全体": group(3), "有机械": group(1), "无机械": group(2)}
    data = dict(policy="candidate", engine="current", iteration=4, panels={"新种子": groups})
    args = (data, dict(policy_sha256="candidate", iteration=4), "current", {"新种子": 1},
            {1: dict(a=[9] + [0]*7, b=[0]*7 + [9])})
    assert route_report(*args)["新种子"]["无机械"] == "equal"
    data["engine"] = "old"
    with pytest.raises(ValueError, match="route endpoint"):
        route_report(*args)
    data["engine"] = "current"
    groups["无机械"]["routes"]["早升"]["after"].reverse()
    with pytest.raises(ValueError, match="route lobby split"):
        route_report(*args)


def test_transfer_counts_origins_once():
    spec = dict(origins=5, salts=2)
    endpoint = dict(policy_sha256="policy", iteration=21)
    report = dict(meta=dict(policy="policy", candidate=21, pairs=8, origins=4, excluded=[9]))
    for split, size in (("dev", 1), ("novel", 1), ("both", 2)):
        for track in ("high", "ordinary", "all"):
            n = size * (2 if track == "all" else 1)
            sample = dict(ranks=[2*n] + [0]*7, comp={"other": 2*n})
            report[split + "_" + track] = dict(n=n, rank=[0, 0, 0], parent=sample, candidate=sample)
    assert transfer_report(report, spec, endpoint)["origins"] == 4
    with pytest.raises(ValueError, match="endpoint"):
        transfer_report(report, spec, dict(endpoint, policy_sha256="wrong"))
    report["novel_high"]["candidate"]["comp"]["other"] = 1
    with pytest.raises(ValueError, match="ranks"):
        transfer_report(report, spec, endpoint)


def test_autonomous_live_requires_opt_in(tmp_path, monkeypatch):
    from tools import live_trial
    monkeypatch.setattr(live_trial, "STATE", tmp_path)
    assert live_trial.stop_requested()
    allow = tmp_path / "ALLOW-LIVE"
    allow.touch()
    assert not live_trial.stop_requested()
    for stop in ("STOP-LIVE", "PAUSE"):
        (tmp_path / stop).touch()
        assert live_trial.stop_requested()
        (tmp_path / stop).unlink()
    allow.unlink()
    assert live_trial.stop_requested()


def test_training_utility_is_separate_from_linear_evaluation():
    groups = {"mech": dict(ranks=[1, 1] + [0]*6), "other": dict(ranks=[0]*7 + [1])}
    sample = dict(fields=dict(seven=dict(by_lobby=groups, utility=.5/3)), terminal_events=3, reward_sum=.5)
    rewards = [1, .5, .25, 0, -.25, -.5, -.75, -1]
    assert check_training_reward(sample, rewards) == .5
    with pytest.raises(ValueError, match="reward sum"):
        check_training_reward(sample, [(9 - 2*i)/7 for i in range(1, 9)])
    groups["other"]["ranks"][7] = 0
    with pytest.raises(ValueError, match="rank counts"):
        check_training_reward(sample, rewards)


def test_actor_tiers_use_current_tier_and_all_decisions():
    curriculum = dict(policy_advantage_weights=[.5, 2.], tier_threshold=5)
    t = dict(counts=[0, 5, 6, 3, 5, 4, 2, 0], high=6, pre_rms=1., post_rms=1.1)
    sample = dict(actor_tiers=t, decisions=25)
    assert check_actor_tiers(sample, curriculum)["high"] == 6
    for change in (dict(high=11), dict(counts=[0]*8), dict(post_rms=float("nan")),
                   dict(pre_rms=.8), dict(post_rms=2.1)):
        with pytest.raises(ValueError):
            check_actor_tiers(dict(sample, actor_tiers={**t, **change}), curriculum)


@pytest.mark.parametrize("version", ["lift14", "link14"])
def test_mixed_origins_rebuild_both_lobbies_and_reject_prior_course_drift(version):
    high = dict(no_mech=1, ranks=[1, 1]+[0]*6, discarded_prefix=42, decisions=7)
    normal = dict(ranks=[0]*7+[1], discarded_prefix=0, decisions=15)
    forks = [[16, 2640, 16, 22, 3, 1], [18, 762, 26, 20, 4, 2]]
    seven = dict(starts=dict(high=high, normal=normal), forks=forks)
    sample = dict(fields=dict(seven=seven), decisions=22, terminal_events=3, seed_range=[16, 19])
    course = dict(version=version)
    assert check_mixed_starts(sample, course) == dict(forks=2, decisions=7, discarded=42)
    with pytest.raises(ValueError, match="mixed origin"):
        check_mixed_starts(sample, dict(version="kit14"))
    high["no_mech"] = 2
    with pytest.raises(ValueError, match="mixed origin"):
        check_mixed_starts(sample, course)
    high["no_mech"] = 1
    forks[1][1] = 26
    with pytest.raises(ValueError, match="mixed lobby"):
        check_mixed_starts(sample, course)


def test_mixed_decision_accounting():
    high = dict(no_mech=1, ranks=[1] + [0]*7, discarded_prefix=22, decisions=3)
    normal = dict(ranks=[0]*7 + [1], discarded_prefix=0, decisions=15)
    fork = [16, 32, 24, 22, 3, 1]
    seven = dict(starts=dict(high=high, normal=normal), forks=[fork])
    sample = dict(fields=dict(seven=seven), decisions=18, terminal_events=2, seed_range=[16, 18])
    assert check_mixed_starts(sample) == dict(forks=1, decisions=3, discarded=22)
    sample["decisions"] += 22
    with pytest.raises(ValueError, match="mixed decision"):
        check_mixed_starts(sample)
    sample["decisions"] -= 22
    fork[2] += 1
    with pytest.raises(ValueError, match="mixed seat"):
        check_mixed_starts(sample)


def test_replacement_chain_and_seats():
    check_replacements([0, 1], [0, 17], [["a", 1, 9], ["b", 9, 17]])
    for changes in ([], [["a", 1, 8]], [["b", 0, 8], ["b", 8, 0]], [["a", 2, 10]]):
        with pytest.raises(ValueError):
            check_replacements([0, 1], [0, 8], changes)


def test_composition_counts_match_top_two_and_winners():
    summary = dict(ranks=[1] * 8, comps={"line": dict(games=8, top2=2, wins=1)})
    check_comps(summary)
    for field, value in (("games", 9), ("wins", 2), ("top2", 1), ("wins", -1)):
        with pytest.raises(ValueError):
            check_comps(dict(summary, comps={"line": dict(summary["comps"]["line"], **{field: value})}))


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


def test_only_passive_hdt_overlay_is_allowed(tmp_path):
    from desktop.client_window import is_hdt_overlay
    exe = tmp_path / "HearthstoneDeckTracker.exe"
    title = "HearthstoneOverlay"
    style = 0x08080028
    assert is_hdt_overlay(title, exe, style)
    for bit in (0x80000, 0x20, 0x08000000):
        assert not is_hdt_overlay(title, exe, style ^ bit)
    assert not is_hdt_overlay("Settings", exe, style)
    assert not is_hdt_overlay(title, None, style)
    assert not is_hdt_overlay(title, tmp_path / "other.exe", style)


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


def test_anchor_rejects_wrong_teacher_and_missing_loss():
    cfg = dict(parent_iteration=9, next_game_seed="100", temperature=3,
               anchor_coefficient=.02, anchor_policy_sha256="parent")
    anchor = dict(policy="teacher", policy_sha256="parent", coef=.02, temperature=3)
    release = dict(training={"kl_anchor": anchor}, policy=dict(path="teacher", sha256="parent"))
    recipe = dict(ppo_contract=dict(root=dict(bc_kl_scale=0),
                                   recipe=dict(temperature=3, value=.5, placement=.05, entropy=.003)))
    weights = anchor_weights(cfg, release, recipe)
    with pytest.raises(ValueError, match="unregistered"):
        anchor_weights({}, release, recipe)
    with pytest.raises(ValueError, match="contract"):
        anchor_weights(dict(cfg, anchor_policy_sha256="other"), release, recipe)
    opt = dict(before={"kl": 0}, after={"kl": .002}, stop="all_minibatches", updated_decisions=1234,
               policy=.01, value=.1, placement=1, entropy=1, anchor=0, anchor_kl=.1, max_grad_norm=.8,
               loss=.109)
    row = dict(iteration=10, sampling=dict(seed_range=[100, 356], terminal_events=256, decisions=1234,
               combat_cutoff_replacements=[], turn_limit_replacements=[]), optimization=opt)
    assert inspect_iteration(row, cfg, weights)["anchor_kl"] == .1
    upgrade = dict(coefficient=.18, tier=4, turns=[7, 10],
                   reduction="all_rows", direction="parent_to_current")
    guarded = dict(cfg, upgrade_marginal_kl=upgrade)
    measured = dict(row, optimization=dict(opt, loss=.1108, upgrade_kl=.01))
    assert inspect_iteration(measured, guarded, weights)["upgrade_kl"] == .01
    with pytest.raises(ValueError, match="unregistered"):
        inspect_iteration(measured, cfg, weights)
    with pytest.raises(ValueError, match="upgrade KL metric"):
        inspect_iteration(row, guarded, weights)
    with pytest.raises(ValueError, match="upgrade KL contract"):
        inspect_iteration(measured, dict(cfg, upgrade_marginal_kl=dict(upgrade, tier=3)), weights)
    for bad in (float("nan"), -.01, .02, 0):
        with pytest.raises(ValueError, match="upgrade KL metric|anchor loss"):
            inspect_iteration(dict(row, optimization=dict(opt, loss=.1108, upgrade_kl=bad)), guarded, weights)
    changed = dict(recipe, natural_ppo=dict(temperature=3, entropy=.001))
    with pytest.raises(ValueError, match="entropy coefficient"):
        anchor_weights(cfg, release, changed)
    updated = dict(cfg, entropy_coefficient=.001)
    active = anchor_weights(updated, release, changed)
    assert active["entropy"] == .001 and recipe["ppo_contract"]["recipe"]["entropy"] == .003
    with pytest.raises(ValueError, match="anchor loss"):
        inspect_iteration(row, updated, active)
    revised = dict(row, optimization=dict(opt, loss=.111))
    assert inspect_iteration(revised, updated, active)["anchor_kl"] == .1
    with pytest.raises(ValueError, match="contract"):
        anchor_weights(updated, release, dict(changed, natural_ppo=dict(temperature=2, entropy=.001)))
    opt["loss"] -= .002
    with pytest.raises(ValueError, match="anchor loss"):
        inspect_iteration(row, cfg, weights)
    opt["anchor_kl"] = 0
    with pytest.raises(ValueError, match="anchor metrics"):
        inspect_iteration(row, cfg, weights)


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
             classifier_sha256="frozen", comps={"line": dict(games=8, top2=2, wins=1)},
             ranks=ranks, bank_sha256="holdout", seed_manifest=digest(tmp_path / "paired.json")))
    spec = dict(n=8, reference=2, reference_sha256="a")
    candidate = dict(iteration=2, policy_sha256="b")
    assert panel(tmp_path, spec, candidate, "holdout")["b"] == ranks
    for side in "ab":
        save(f"{side}/{side}.json", dict(arena=dict(engine="plain", holdout_bank_sha256="holdout")))
    assert panel(tmp_path, spec, candidate, "holdout", "plain")["a"] == ranks
    save("b/b.json", dict(arena=dict(engine="lesson", holdout_bank_sha256="holdout")))
    with pytest.raises(ValueError, match="evaluation arena"):
        panel(tmp_path, spec, candidate, "holdout", "plain")
    save("original.json", list(range(8)))
    configured = dict(spec, seeds=tmp_path.name + "/original.json", seeds_sha256=digest(tmp_path / "original.json"))
    assert panel(tmp_path, configured, candidate, "holdout")["replacements"] == 0
    save("original.json", list(reversed(range(8))))
    with pytest.raises(ValueError):
        panel(tmp_path, configured, candidate, "holdout")
    with pytest.raises(ValueError):
        panel(tmp_path, spec, candidate, "train")
    with pytest.raises(ValueError):
        panel(tmp_path, spec, dict(candidate, policy_sha256="a"), "holdout")
    save("paired.json", [1] * 8)
    with pytest.raises(ValueError):
        panel(tmp_path, spec, candidate, "holdout")
