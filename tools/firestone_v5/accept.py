"""Decide v5 qualification from full-game evidence and an isolated reward probe."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from bank_receipt import digest, publish
from v4_summarize import environment, fight_rows, load, paired, read, risk


ROOT = Path.cwd()
SCENARIOS = read(ROOT / "plan.json")["ladder_scenarios"]


def early_concordance(a, b):
    count = Counter()
    for seed, (old_row, old_boards, old_bouts) in a.items():
        new_row, new_boards, new_bouts = b[seed]
        old_rounds = {r["turn"]: r for r in old_row["rounds"]}
        new_rounds = {r["turn"]: r for r in new_row["rounds"]}
        for turn in range(1, 10):
            assert old_rounds.get(turn) == new_rounds.get(turn)
            assert old_boards[turn] == new_boards[turn]
            assert old_bouts.get(turn) == new_bouts.get(turn)
            count[turn] += bool(old_boards[turn])
    return count


def pooled(field, turns):
    combats = Counter()
    for turn in turns:
        combats.update(field["turns"][turn]["combats"])
    n = sum(combats[key] for key in ("win", "tie", "loss"))
    assert n and combats["loss"]
    return {"fights": n, "loss_rate": combats["loss"] / n,
            "mean_loss_damage": combats["loss_damage_total"] / combats["loss"]}


def tail_exposure(fights):
    path=Path(read(ROOT / 'banks/holdout.json')['bank']).with_name('extension.jsonl')
    with path.open() as stream:
        by_source={r['seed']:r for line in stream if (r:=json.loads(line))}
    seen=Counter()
    by_turn=defaultdict(Counter)
    for _, boards, bouts in fights.values():
        for turn, opponents in boards.items():
            for frame in opponents.values():
                receipt=by_source[frame['donor']]
                seen['all_boards']+=1
                seen['offline_tail_boards']+=turn>receipt['anchor']
        for turn,bout in bouts.items():
            frame=boards[turn].get(bout['opponent'])
            if frame is None:
                continue
            receipt=by_source[frame['donor']]
            total=by_turn[turn]
            total['live_fights']+=1
            if turn>receipt['anchor']:
                total['offline_tail_fights']+=1
                total['tail_uses_recruit_health_alternate']+=any(
                    t<=turn for t,*_ in receipt['recruit_health_conditioning']+receipt['mandatory_choice_conditioning'])
    return {'boards':seen,'by_turn':by_turn}


def field():
    old, old_info = load("bank", "v4-1880")
    new, new_info = load("bank", "v5-1880")
    a, b = fight_rows(old), fight_rows(new)
    early = early_concordance(a, b)
    target = defaultdict(list)
    for panel in read(ROOT / "human-reference.json")["panels"].values():
        for row in panel:
            target[row["turn"]].append(row)
    old_field, new_field = environment(a, target), environment(b, target)
    middle_a, middle_b = (pooled(report, range(10, 15)) for report in (old_field, new_field))
    late_a, late_b = (pooled(report, range(15, 19)) for report in (old_field, new_field))
    duels = [sum(new_field["turns"][t]["duel"][k] for t in range(14, 18)) for k in ("half", "duel")]
    mechanisms = (old_field["mechanisms"]["T15+"], new_field["mechanisms"]["T15+"])
    mechanism_delta = {key: mechanisms[1][key] / mechanisms[1]["fights"] -
                        mechanisms[0][key] / mechanisms[0]["fights"]
                        for key in ("with_shields_lost", "with_venom_kills", "with_deathrattles", "with_reborns")}
    performance = read(ROOT / "bank-performance.json")
    rates = {key: sum(x["decisions_per_second"] for x in rows) / len(rows)
             for key, rows in performance["rates"].items()}
    tests = {
        "early_exact": all(early.values()),
        "no_runtime_substitutions": not any(new_field["sources"][k] for k in ("splices", "live_frames")),
        "comparable_mid_pressure": abs(middle_b["loss_rate"] - middle_a["loss_rate"]) <= .035,
        "comparable_late_pressure": abs(late_b["loss_rate"] - late_a["loss_rate"]) <= .09,
        "comparable_damage": abs(late_b["mean_loss_damage"] - late_a["mean_loss_damage"]) <= 3.0,
        "duel_continuity": duels[1] >= 200 and duels[0] / duels[1] <= .015,
        "mechanism_profile": all(abs(d) <= .12 for d in mechanism_delta.values()),
        "throughput_floor": rates["v5"] >= .9 * rates["v4"],
    }
    report = {"games": len(old), "old": old_info, "new": new_info, "early_identical_by_turn": early,
              "v4": old_field, "v5": new_field, "middle_pressure": [middle_a, middle_b],
              "late_pressure": [late_a, late_b], "mechanism_share_delta": mechanism_delta,
              "duel_half": duels, "score": paired(old, new, SCENARIOS), "throughput": rates,
              "tail_exposure":tail_exposure(b),
              "tests": tests, "passed": all(tests.values())}
    publish(ROOT / "bank-assessment.json", report)
    print(tests, flush=True)
    if not report["passed"]:
        raise SystemExit("v5 failed its preregistered environment gates")
    restore=ROOT / "preflight-restore.json"
    if restore.is_file():
        receipt=read(restore)
        assert not receipt["ready"] and receipt["iteration"]==1880 and receipt["optimizer_updates_executed"]==0
        assert receipt["engine"]==new_info["engine"] and receipt["selected"]==read(ROOT / "plan.json")["approved_plan_reward"]
        assert receipt["plan_sha256"]==digest(ROOT / "plan.json")
        assert receipt["bank_sha256"]==read(ROOT / "banks/train.json")["sha256"]
        publish(ROOT / "preflight.json",{**receipt,"ready":True})


def reward():
    a, a_info = load("reward", "v5-A")
    b, b_info = load("reward", "v5-B")
    control, control_info = load("reward", "v5-control-A")
    assert a_info == b_info == control_info
    metrics = paired(a, b, SCENARIOS)
    field_gain = paired(control, a, SCENARIOS)
    decisive = metrics["net_reference"]["ci95"][0] > 0
    protects_podium = all(metrics[k]["delta"] >= -.01 for k in ("first", "top2"))
    protects_tail = metrics["bottom2"]["delta"] < .01 and metrics["eighth"]["delta"] < .005
    robust = all(metrics[f"net_{k}"]["delta"] >= 0 for k in SCENARIOS)
    selected = "B" if protects_podium and protects_tail and robust else "A"
    plan = read(ROOT / "plan.json")
    operations = {}
    for arm in ("A", "B", "control-A"):
        stop = 1880 + plan["probe_rounds"]
        smoke = read(ROOT / arm / "smoke-1882.json")
        probe = read(ROOT / arm / f"probe-{stop}.json")
        assert (smoke["start"], smoke["end"], probe["start"], probe["end"]) == (1880, 1882, 1882, stop)
        assert probe["input_sha256"] == smoke["checkpoint_sha256"]
        rows = [read(ROOT / arm / f"iteration-{i:03}.json") for i in range(1881, stop + 1)]
        samples = [row["sampling"] for row in rows]
        decisions = sum(row["decisions"] for row in samples)
        runtime = sum(sum(row[key] for key in ("rollout_seconds", "update_seconds", "checkpoint_seconds")) for row in samples)
        games = sum(row["terminal_events"] for row in samples)
        assert games == plan["probe_rounds"] * plan["games_per_update"]
        operations[arm] = {"games": games, "decisions": decisions, "decisions_per_second": decisions / runtime,
                           "games_per_second": games / runtime,
                           "optimizer_steps": sum(r["optimization"]["optimizer_steps"] for r in rows)}
    report = {"games": len(a), "arm_info": a_info, "selected": selected,
              "field_training_comparison_same_reward": field_gain,
              "field_training_gate": field_gain["net_reference"]["ci95"][1] >= -1.5,
              "plausible_gain_is_significant": decisive,
              "protects_podium_point_estimates": protects_podium, "protects_tail_point_estimates": protects_tail,
              "all_ladder_point_estimates_nonnegative": robust, "metrics": metrics, "operations": operations,
              "risk": {arm: {key: risk(rows, utility) for key, utility in SCENARIOS.items()}
                       for arm, rows in (("A", a), ("B", b))}}
    publish(ROOT / "reward-assessment.json", report)
    print({k: v for k, v in report.items() if k not in ("risk", "metrics", "field_training_comparison_same_reward")}, flush=True)


def promotion():
    plan = read(ROOT / "plan.json")
    arm = read(ROOT / "preflight.json")["selected"]
    results = {}
    for field in ("v5", "v4"):
        before, old = load("independent", f"{field}-1880")
        after, new = load("independent", f"{field}-{arm}")
        assert len(after) >= plan["gates"]["production_minimum_independent_games"]
        assert new["engine"] == old["engine"] and new["iteration"] > old["iteration"] == 1880
        metrics = paired(before, after, SCENARIOS)
        checks = {"reference_net_positive": metrics["net_reference"]["ci95"][0] > 0,
                  "harsher_no_clear_drop": metrics["net_harsher"]["delta"] >= 0,
                  "first_growth": metrics["first"]["ci95"][0] > 0,
                  "top_two_growth": metrics["top2"]["ci95"][0] > 0,
                  "bottom_two_guard": metrics["bottom2"]["ci95"][1] < .01,
                  "eighth_guard": metrics["eighth"]["ci95"][1] < .005}
        results[field] = {"games": len(after), "metrics": metrics, "checks": checks, "iteration": new["iteration"],
                          "risk": {k: risk(rows, SCENARIOS["reference"])
                                   for k, rows in (("before", before), ("after", after))}}
    report = {"fields": results, "passed": all(all(row["checks"].values()) for row in results.values())}
    publish(ROOT / "independent-assessment.json", report)
    print({k: row["checks"] for k, row in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("field", "reward", "promote"))
    {"field": field, "reward": reward, "promote": promotion}[parser.parse_args().stage]()
