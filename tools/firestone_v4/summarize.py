"""Measure opponent continuity, combat pressure and paired ladder-policy strength."""

from collections import Counter, defaultdict
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path.cwd()
BASE = 1880
ROUNDS = range(1, 19)
PERCENTILES = [10, 25, 50, 75, 90]


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def save(path, content):
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    draft.replace(path)


def load(panel, label):
    rows = []
    engines, iterations = set(), set()
    paths = sorted((ROOT / f"evaluation/{panel}/{label}").glob("*.json.gz"))
    for path in paths:
        with gzip.open(path, "rt") as stream:
            part = json.load(stream)
        rows.extend(part["rows"])
        engines.add(part["engine"])
        iterations.add(part["iteration"])
    keys = ("seed", "seat", "lobby")
    specs = read(ROOT / f"{panel}-seeds.json")
    assert len(rows) == len(specs), (panel, label, len(rows), len(specs))
    assert all(all(row[k] == spec[k] for k in keys) for row, spec in zip(rows, specs, strict=True))
    assert len(engines) == len(iterations) == 1
    return rows, {"engine": engines.pop(), "iteration": iterations.pop()}


def fight_rows(rows):
    results = {}
    for row in rows:
        warband = row["warband"]
        boards = defaultdict(dict)
        for x in warband["installed"] + warband.get("continued_boards", []):
            assert x["seat"] not in boards[x["turn"]]
            boards[x["turn"]][x["seat"]] = x
        results[row["seed"]] = (row, boards, {c["turn"]:c for c in warband["focal_combats"]})
    return results


def pctl(values):
    return np.percentile(values, PERCENTILES).round(2).tolist() if values else []


def risk(rows, ladder):
    scores = np.asarray(ladder, dtype=int)
    counts = np.bincount([row["rank"] for row in rows], minlength=9)[1:]
    profile = np.zeros(int(scores.max() - scores.min()) + 1)
    profile[scores - scores.min()] = counts / counts.sum()
    answer = {}
    for horizon in (20, 100):
        dist = np.array([1.])
        for _ in range(horizon):
            dist = np.convolve(dist, profile)
        scores_in_window = np.arange(len(dist)) + int(scores.min()) * horizon
        bottom = np.minimum(dist, np.clip(.1 - (dist.cumsum() - dist), 0, 1))
        answer[horizon] = {"negative_probability": float(dist[scores_in_window < 0].sum()),
                           "bottom_decile_mean_points": float(np.dot(scores_in_window, bottom) / .1)}
    return answer

def environment(fights, target):
    focal_by_turn = defaultdict(list)
    real_turn = defaultdict(Counter)
    survival = defaultdict(Counter)
    trades = defaultdict(Counter)
    mech = defaultdict(Counter)
    coplayers = defaultdict(Counter)
    fill = Counter()
    formation = Counter()
    for row, boards, bouts in fights.values():
        fill.update({"bank_frames": len(row["warband"]["installed"]), "splices": row["warband"]["splices"],
                     "live_frames": len(row["warband"].get("continued_boards", []))})
        fill["games_touched"] += bool(row["warband"].get("continued_boards"))
        formation.update(row["formations"])
        for turn, bout in bouts.items():
            current = boards[turn]
            living_seats = 1 + len(current)
            coplayers[turn][living_seats] += 1
            other = current.get(bout["opponent"])
            before = boards.get(turn - 1, {}).get(bout["opponent"])
            prev = bouts.get(turn - 1)
            c = survival[turn]
            c["fights"] += 1
            c["last_if_eliminated"] += turn == max(bouts) and row["rank"] != 1
            if other:
                focal_by_turn[turn].append((row["lobby"], other["power"]))
                real_turn[turn].update((bout["outcome"],))
                if bout["outcome"] == "loss":
                    real_turn[turn]["loss_damage_total"] += bout["damage"]
            if other and before and prev and prev["opponent"] == bout["opponent"]:
                if living_seats == 2 and len(boards[turn - 1]) == 1:
                    d = trades[turn]
                    d["duel"] += 1
                    if (other["power"] + 1) * 2 <= before["power"] + 1:
                        d["half"] += 1
                        d["loss_to_win_after_half"] += prev["outcome"] == "loss" and bout["outcome"] == "win"
            if outcome := bout.get("mechanism"):
                bucket = "T1-9" if turn <= 9 else "T10-14" if turn <= 14 else "T15+"
                mech[bucket]["fights"] += 1
                for key in ("shields_lost", "venom_kills", "deathrattles", "summons", "reborns"):
                    mech[bucket]["with_" + key] += outcome[key] > 0
    by_turn = {}
    for turn in ROUNDS:
        boards = focal_by_turn[turn]
        ref = target.get(turn, [])
        subset = {l for l, _ in boards} & {r["lobby"] for r in ref}
        ref_counts = Counter(r["lobby"] for r in ref if r["lobby"] in subset)
        counts = Counter(l for l, _ in boards if l in subset)
        weighted = sorted((p, ref_counts[l] / counts[l]) for l, p in boards if l in subset)
        if weighted:
            xs, ws = zip(*weighted, strict=True)
            w = np.cumsum(ws)
            matched = np.interp(np.asarray(PERCENTILES)/100, w/w[-1], xs).round(2).tolist()
        else:
            matched = []
        by_turn[turn] = {
            "faced": len(boards), "q": pctl([p for _, p in boards]), "matched_q": matched,
            "matching_human_boards": sum(ref_counts.values()), "survivors_in_lobby": coplayers[turn],
            "combats": real_turn[turn], "survival": survival[turn], "duel": trades[turn],
        }
    return {"turns": by_turn, "sources": fill, "formations": formation, "mechanisms": mech}


def paired(a, b, scenarios):
    ranks = np.array([[row["rank"] for row in arm] for arm in (a,b)], dtype=np.int64)
    groups = np.unique([row["lobby"] for row in a], return_inverse=True)[1]
    n = int(groups.max() + 1)
    counts = np.bincount(groups)
    rng = np.random.default_rng(37201880)
    cluster = rng.multinomial(n, [1/n] * n, size=12000)
    normalizer = cluster @ counts
    panels = dict(rank=ranks, first=(ranks == 1), top2=(ranks <= 2), top4=(ranks <= 4), bottom2=(ranks >= 7),
                  eighth=(ranks == 8), seventh=(ranks == 7))
    panels.update({f"net_{k}": np.asarray(v)[ranks-1] for k,v in scenarios.items()})
    out = {}
    for metric, samples in panels.items():
        delta = samples[1].astype(float) - samples[0]
        bucket = np.bincount(groups, weights=delta)
        interval = np.percentile((cluster @ bucket) / normalizer, [2.5,97.5]).tolist()
        out[metric] = dict(old=float(samples[0].mean()), new=float(samples[1].mean()),
                           delta=float(delta.mean()), ci95=interval)
    return out


def bank_report():
    old, old_record = load("bank", "v3-1880")
    new, new_record = load("bank", "v4-1880")
    prev, after = fight_rows(old), fight_rows(new)
    human = read(ROOT / "human-reference.json")
    target = defaultdict(list)
    for rows in human["panels"].values():
        for row in rows:
            target[row["turn"]].append(row)
    legacy, candidate = environment(prev, target), environment(after, target)
    concordance = defaultdict(Counter)
    for seed, (row, previous, bouts) in prev.items():
        updated_row, current, new_bouts = after[seed]
        old_rounds = {r["turn"]: r for r in row["rounds"]}
        new_rounds = {r["turn"]: r for r in updated_row["rounds"]}
        for turn in old_rounds.keys() | new_rounds.keys():
            count = concordance[turn]
            count["games"] += 1
            core_fight = lambda b: {k:v for k,v in b.items() if k != "mechanism"} if b else None
            count["same_positions"] += (old_rounds.get(turn) == new_rounds.get(turn)
                                        and previous[turn] == current[turn]
                                        and core_fight(bouts.get(turn)) == core_fight(new_bouts.get(turn)))
    human_turns = {}
    for turn, records in target.items():
        uploader = [r for r in human["panels"]["uploader"] if r["turn"] == turn]
        losses = [r for r in uploader if r["outcome"] == "loss"]
        damages = [r["loss_damage"] for r in losses if isinstance(r["loss_damage"], int)]
        human_turns[turn] = {"boards": len(records), "q": pctl([r["power"] for r in records]),
                            "uploader_outcome": Counter(r["outcome"] for r in uploader if r["outcome"]),
                            "uploader_loss_damage_median": float(np.median(damages)) if damages else None}
    hard_cut = range(14,18)
    assert candidate["sources"]["splices"] == 0
    assert candidate["sources"]["live_frames"] > 0
    early_exact = all(concordance[t]["same_positions"] == concordance[t]["games"] for t in range(1,10))
    old_duels, new_duels = [sum(panel["turns"][t]["duel"]["duel"] for t in hard_cut) for panel in (legacy,candidate)]
    old_half, new_half = [sum(panel["turns"][t]["duel"]["half"] for t in hard_cut) for panel in (legacy,candidate)]
    mid_pressure_covered = all(candidate["turns"][t]["faced"] >= .85 * legacy["turns"][t]["faced"] for t in range(10,13))
    gate = bool(early_exact and mid_pressure_covered and new_duels >= 30 and new_half/new_duels < old_half/old_duels)
    report = {"games":len(old), "v3": legacy, "v4": candidate, "old": old_record, "new": new_record,
              "concordance": concordance, "human": human_turns, "passed":gate,
              "duel_gate":{"turns":[14,17], "old_half":old_half,"old_duels":old_duels,
                           "new_half":new_half,"new_duels":new_duels},
              "score":paired(old,new,read(ROOT/"plan.json")["ladder_scenarios"])}
    save(ROOT / "bank-assessment.json", report)
    print(json.dumps({"passed":gate,"duels":report["duel_gate"],"sources":candidate["sources"],
                      "mechanisms":candidate["mechanisms"]}), flush=True)
    if not gate:
        raise SystemExit("Candidate bank did not meet its qualification criteria")


def recipe_report():
    plan = read(ROOT / "plan.json")
    a, info_a = load("dev", "v4-A")
    b, info_b = load("dev", "v4-B")
    end = BASE + plan["probe_rounds"]
    assert info_a == info_b and info_a["iteration"] == end
    results = paired(a,b,plan["ladder_scenarios"])
    gates = plan["gates"]
    # Penalize a clear loss of wins or low-finishes deterioration before switching
    # the default objective on one brief intervention.
    select_b = (results["net_reference"]["ci95"][0] > gates["short_net_gain_ci_lower_gt"]
                and results["first"]["ci95"][0] > -gates["short_first_loss_pp"]/100
                and results["top2"]["ci95"][0] > -gates["short_top2_loss_pp"]/100
                and results["bottom2"]["ci95"][1] < gates["short_bottom2_rise_pp"]/100
                and results["eighth"]["ci95"][1] < gates["short_eighth_rise_pp"]/100)
    selected = "B" if select_b else "A"
    operations = {}
    for arm in ("A","B"):
        smoke = read(ROOT / arm / "smoke-1882.json")
        probe = read(ROOT / arm / f"probe-{end}.json")
        assert probe["input_sha256"] == smoke["checkpoint_sha256"] and probe["start"] == smoke["end"]
        assert probe["next_seed"] - smoke["next_seed"] == (end-1882)*plan["games_per_update"]
        report = [read(ROOT / arm / f"iteration-{t:03}.json") for t in range(BASE+1,end+1)]
        rollouts = sum(t["sampling"]["decisions"] for t in report)
        seconds_rollout = sum(t["sampling"]["rollout_seconds"] for t in report)
        seconds_training = sum(t["sampling"]["rollout_seconds"] + t["sampling"]["update_seconds"]
                               + t["sampling"]["checkpoint_seconds"] for t in report)
        operations[arm] = {"decisions":rollouts,"rollout_decisions_s":rollouts/seconds_rollout,
                           "end_to_end_decisions_s":rollouts/seconds_training,
                           "end_to_end_games_s":len(report)*plan["games_per_update"]/seconds_training,
                           "smoke":smoke,"probe":probe,
                           "optimizer_steps":sum(t["optimization"]["optimizer_steps"] for t in report)}
    save(ROOT / "recipe-assessment.json", {"games":len(a),"scores":results,"selected":selected,"operations":operations,
                                          "risk": {arm: risk(rows, plan["ladder_scenarios"]["reference"])
                                                   for arm, rows in (("A", a), ("B", b))}})
    assert read(ROOT / "bank-assessment.json")["passed"]
    checkpoint = ROOT / selected / f"snapshot-{end}.pt"
    assert digest(checkpoint) == operations[selected]["probe"]["checkpoint_sha256"]
    save(ROOT / "preflight.json", {"ready":True,"selected":selected,"engine":info_a["engine"],
                                  "iteration":end,"checkpoint":str(checkpoint),"checkpoint_sha256":digest(checkpoint),
                                  "bank_sha256":read(ROOT/"banks/train.json")["sha256"],
                                  "wheel_sha256":read(ROOT/"wheel.json")["sha256"],"plan_sha256":digest(ROOT/"plan.json"),
                                  "independent_seed_manifest_sha256":digest(ROOT/"independent-seeds.json")})
    print(json.dumps({"selected":selected,"results":results,"operations":operations}), flush=True)


def promotion_report():
    plan = read(ROOT / "plan.json")
    arm = read(ROOT / "preflight.json")["selected"]
    baseline, initial = load("independent", "v4-1880")
    candidate, trained = load("independent", f"v4-{arm}")
    assert trained["engine"] == initial["engine"] and trained["iteration"] > BASE + plan["probe_rounds"]
    assert len(candidate) >= plan["gates"]["production_minimum_independent_games"]
    scores = paired(baseline, candidate, plan["ladder_scenarios"])
    gates = {
        "net_gain": scores["net_reference"]["ci95"][0] > 0,
        "harsher_nondecreasing": scores["net_harsher"]["delta"] >= 0,
        "top2_gain": scores["top2"]["ci95"][0] > 0,
        "first_gain": scores["first"]["ci95"][0] > 0,
        "bottom2_guard": scores["bottom2"]["ci95"][1] < .01,
        "eighth_guard": scores["eighth"]["ci95"][1] < .005,
    }
    report = {"games":len(candidate),"checkpoint_iteration":trained["iteration"],"scores":scores,"offline_pass":all(gates.values()),
              "gates":gates,"risk":{label:risk(rows,plan["ladder_scenarios"]["reference"])
                                    for label,rows in (("1880",baseline),(arm,candidate))}}
    save(ROOT / "independent-assessment.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    {"bank":bank_report, "recipe":recipe_report, "promote":promotion_report}[sys.argv[1]]()
