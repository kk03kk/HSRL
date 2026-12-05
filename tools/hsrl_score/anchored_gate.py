"""Check an anchored policy on unseen full games before spending more PPO budget."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from taverngym._core import WarbandBank

from anchored_checkpoint import load_policy
from armor_teaching import examples as armor_examples, witness
from coach_chains import play as play_chain
from coach_data import Curriculum, pair_sources
from coach_panel import play
from evaluate import runner, verify_runtime
from score import compare, locked_assets, publish, read, sha, tenths


def main(args):
    protocol = read(args.protocol)
    verify_runtime(args.arena, protocol['arena'])
    holdout, train, _ = locked_assets(args.arena, protocol)
    assert sha(train['bank']) == train['sha256']
    specs = read(args.manifest)
    assert {r['seed'] for group in specs for r in group}.isdisjoint(r['seed'] for r in holdout)
    bank = WarbandBank(train['bank'])
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    frozen = runner(args.arena)
    baseline, _ = frozen.load_model(str(args.baseline))
    candidate, (iteration, _) = load_policy(args.candidate, frozen)
    curriculum = Curriculum(args.cases)
    template = curriculum.sources['v1.2-t3-whelp-crew-sprout']
    with gzip.open(args.states, 'rt', encoding='utf8') as stream:
        cases = list(pair_sources(list(map(json.loads, stream)), template['players'][0],
                                  np.random.default_rng(60153)))
    anchor = read(args.cases / 'armor-stash-v1.2-t7/snapshot.json')
    armor_cases = [r for r in armor_examples(args.states.parent, 1, anchor) if r['kind'] == 'hold_high']
    assert len(armor_cases) >= 100
    results, raw = [], []
    for policy in (baseline, candidate):
        opening, totals, rows = Counter(), Counter(), []
        for group in specs:
            after, counters = play(frozen, group, policy, bank, candidate.guidance, fine_economy=True)
            opening.update(counters['opening'])
            totals.update(counters['steps'])
            for row in after:
                row['score_tenths'] = tenths(protocol, row['rank'])
            rows.extend(after)
        routes = [play_chain(policy, state, seat, curriculum.ids['crew'], curriculum.ids['whelp'])
                  for state, seat in cases]
        armor_moves = witness(armor_cases, policy).argmax(1).tolist()
        armor_casts = sum(move == row['action'] for row, move in zip(armor_cases, armor_moves, strict=True))
        results.append(dict(opening=opening, steps=totals, ranks=Counter(r['rank'] for r in rows),
                            high_armor_replay=dict(n=len(armor_cases), casts=armor_casts),
                            t3=dict(n=len(routes), complete=sum(r['complete'] for r in routes),
                                    start_probability=float(np.median([r['start_p2'] for r in routes])))))
        raw.append(rows)
    comparison = compare(protocol, *raw)
    previous, new = results
    odds = new['steps']
    armor_good = odds['armor_below_five_taken'] / max(1, odds['armor_below_five_eligible'])
    armor_replay = new['high_armor_replay']
    armor_no_value = odds['armor_above_five_taken']
    checks = dict(score=comparison['delta'] >= -.03 and comparison['delta_ci95'][0] >= -.075,
                  armor=armor_no_value <= .35 * previous['steps']['armor_above_five_taken'] and
                  armor_replay['casts'] <= .2 * armor_replay['n'] and armor_good >= .8,
                  apple=new['opening']['n'] >= 4 and 2 * new['opening']['complete'] >= new['opening']['n'],
                  two_plus_three=new['t3']['complete'] >= max(3, previous['t3']['complete']))
    publish(args.output, dict(iteration=iteration, candidate_sha256=sha(args.candidate),
                              baseline_sha256=sha(args.baseline), seed_sha256=sha(args.manifest),
                              n=len(raw[0]), score=comparison, baseline=previous, candidate=new,
                              checks=checks, accepted=all(checks.values())))
    print(checks, comparison, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'arena', 'manifest', 'cases', 'states', 'baseline', 'candidate', 'output'):
        parser.add_argument(name, type=lambda name: Path(name).resolve())
    main(parser.parse_args())
