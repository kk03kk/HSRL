"""Compare actual combat and boards from two completed V2.0 monitoring panels."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from evaluate_v13 import read, sha
from report_curve_champions import export_champions, load_evaluation
from report_global_curve import q
from score_v13 import describe


def read_stage(stage):
    release_path = stage / "project/deploy/37.2-v2.0.json"
    release = read(release_path)
    arena, panel = release["arena"], release["evaluation"]
    runtime = stage / "project" / arena["runtime"]
    seed_path = runtime / panel["seed_manifest"]
    assert sha(seed_path) == panel["seed_manifest_sha256"]
    specs = read(seed_path)
    assert len(specs) == panel["games"]
    endpoint = read(stage / "endpoint.json")
    assert sha(stage / "final-policy.pt") == endpoint["policy_sha256"]
    identity = dict(engine=arena["engine"], wheel_sha256=arena["wheel_sha256"], iteration=endpoint["iteration"],
                    seed_manifest=panel["seed_manifest_sha256"], policy=endpoint["policy_sha256"],
                    bank=arena["holdout_bank_sha256"], ghost_policy=arena["ghost_policy"])
    rows, champions, digests = load_evaluation(stage / "evaluation", specs, identity, panel["shard_size"], sha(release_path))
    catalog = read(runtime / "source/crates/taverngym/data/cards-37.2.json")["cards"]
    return specs, rows, champions, identity, catalog, digests, panel["placement_reward_tenths"]


def turns(rows):
    exported = {}
    for seed, row in rows.items():
        warband = row["warband"]
        installed = {(b["turn"], b["seat"]):b for b in warband["installed"]}
        ghosts = dict(warband.get("curve_ghosts", []))
        fights = {entry["turn"]:entry for entry in warband["focal_combats"]}
        last = row["rounds"][-1]["turn"]
        for board in row["rounds"]:
            t = board["turn"]
            fight = fights.get(t)
            opponent = None
            if fight:
                foe = fight["opponent"]
                opponent = ghosts[t] if foe is None else installed[t, foe]
            exported.setdefault(t, {})[seed] = dict(
                power=board["attack"]+board["health"], tier=board["tier"],
                opponent=opponent, fight=fight, eliminated=(last == t and row["rank"] > 1),
            )
    return exported


def digest_board(states):
    loss = []
    opponents, active = [], []
    outcomes, mechanisms = Counter(), Counter()
    for row in states:
        fight, opponent = row["fight"], row["opponent"]
        if fight is None:
            continue
        outcomes[fight["outcome"]] += 1
        opponents.append(opponent["power"])
        if fight["opponent"] is not None:
            active.append(opponent["power"])
        if fight["outcome"] == "loss":
            loss.append(fight["damage"])
        observed = fight.get("mechanism") or {}
        for mechanic in ("shields_lost", "venom_kills", "deathrattles", "reborns"):
            mechanisms[mechanic] += bool(observed.get(mechanic))
    return dict(reached=len(states), own_power=q(row["power"] for row in states),
                tiers=Counter(row["tier"] for row in states),
                matched_opponent_power=q(opponents), live_opponent_power=q(active),
                ghost=len(opponents)-len(active), combat=outcomes, mean_loss_damage=mean(loss) if loss else None,
                eliminated=sum(row["eliminated"] for row in states), mechanism_fights=mechanisms)


def main(args):
    before, after = map(read_stage, (args.before, args.after))
    assert before[0] == after[0] and before[-1] == after[-1]
    assert all(before[3][key] == after[3][key] for key in before[3] if key not in ("iteration", "policy"))
    args.output.mkdir(parents=True, exist_ok=True)
    champions = export_champions(args.output, after[2], after[4], {"hammer": "五本及以上硬锤"})
    phases = [turns(stage[1]) for stage in (before, after)]
    table = {}
    for turn in sorted(phases[0].keys() | phases[1].keys()):
        a, b = (phase.get(turn, {}) for phase in phases)
        common = sorted(a.keys() & b.keys())
        table[turn] = dict(before=digest_board(list(a.values())), after=digest_board(list(b.values())),
                           common_before=digest_board([a[seed] for seed in common]),
                           common_after=digest_board([b[seed] for seed in common]))
    result = dict(
        identity_before=before[3], identity_after=after[3],
        shard_sha256_before=before[5], shard_sha256_after=after[5],
        before=describe([row["rank"] for row in before[1].values()], before[-1]),
        after=describe([row["rank"] for row in after[1].values()], after[-1]),
        rounds=table, champions=Counter(row[1] for row in champions),
    )
    temp = args.output / "diagnostics.pending"
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    temp.replace(args.output / "diagnostics.json")
    print(json.dumps({k:result[k] for k in ("before", "after", "champions")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "output"):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
