"""Audit completed autonomous stages against the frozen V1.2 ranked panel."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median

from score import compare, ledger, mean_score, publish, read, sha
from teaching_report import percentiles


def profile(directory, evidence):
    boards = defaultdict(list)
    terminal = Counter()
    for name, expected in sorted(evidence['shard_sha256'].items()):
        path = directory / name
        if sha(path) != expected:
            raise ValueError(f'Ranked shard changed after scoring: {path}')
        with gzip.open(path, 'rt', encoding='utf8') as stream:
            for row in json.load(stream)['rows']:
                battle = {m['turn']: m for m in row['warband']['focal_combats']}
                installed = {(f['turn'], f['seat']): f for f in row['warband']['installed']}
                for frame in row['rounds']:
                    turn = frame['turn']
                    fight = battle.get(turn)
                    enemy = installed.get((turn, fight['opponent'])) if fight else None
                    boards[turn].append((frame['attack'] + frame['health'], fight, enemy))
                terminal.update(row.get('formations', ()))
    rounds = {}
    for turn, states in sorted(boards.items()):
        live = [(fight, enemy) for _, fight, enemy in states if enemy is not None]
        defeats = [fight['damage'] for fight, _ in live if fight['outcome'] == 'loss']
        rounds[turn] = dict(
            reached=len(states), own=percentiles(s[0] for s in states),
            encountered=percentiles(enemy['power'] for _, enemy in live),
            live_fights=len(live), results=Counter(f['outcome'] for f, _ in live),
            mean_lost_damage=mean(defeats) if defeats else None,
        )
    return dict(rounds=rounds, native_formation_counts=terminal)


def training(stage, end):
    experiment = read(stage / 'experiment.json')
    start = experiment['parent_iteration']
    groups = defaultdict(list)
    for iteration in range(start + 1, end + 1):
        row = read(stage / f'training/iteration-{iteration:03}.json')
        sample, opt = row['sampling'], row['optimization']
        expected = 'high' if (iteration - start) % experiment['pressure_every'] == 0 else 'v6'
        assert row['iteration'] == iteration and sample['pressure_arm'] == expected
        seed = experiment['first_seed'] + (iteration - 1) * 256
        assert sample['seed_range'] == [seed, seed + 256] and sample['terminal_events'] == 256
        assert opt['optimizer_steps'] and isfinite(opt['loss']) and opt['before']['log_ratio_rms'] <= .03
        if 'coach' in experiment:
            params = experiment['coach']
            coefficient = params['initial_weight'] * max(0, 1 - (iteration - start - 1) / params['rounds'])
            assert abs(sample['coach_weight'] - coefficient) <= 1e-10
        groups[expected].append((sample, opt))

    def group(rows):
        return dict(
            rounds=len(rows), games=sum(s['terminal_events'] for s, _ in rows),
            decisions=sum(s['decisions'] for s, _ in rows),
            rollout_decisions_per_second_p50=median(s['decisions'] / s['rollout_seconds'] for s, _ in rows),
            rollout_games_per_second_p50=median(s['terminal_events'] / s['rollout_seconds'] for s, _ in rows),
            median_training_score=median(s['fields']['seven']['utility'] for s, _ in rows),
            max_same_policy_rms=max(o['before']['log_ratio_rms'] for _, o in rows),
            max_round_kl=max(o['after']['kl'] for _, o in rows),
            turn_limit_replacements=sum(len(s['turn_limit_replacements']) for s, _ in rows),
            no_coach_rounds=sum(not s.get('coach_weight') for s, _ in rows),
        )

    return dict(start=start, end=end, arms={key: group(rows) for key, rows in groups.items()})


def main(root, arena, champion):
    stages = [root / name for name in ('phase-a', 'phase-b')]
    protocol = read(stages[0] / '37.2-hsrl-score.json')
    champion_hash, path = (champion / 'endpoint.sha256').read_text().split(maxsplit=1)
    champion_path = Path(path.strip())
    assert sha(champion_path) == champion_hash
    baseline, base_receipt = ledger(arena, protocol, champion / 'heldout', champion_hash)
    models = {'V1.2': dict(checkpoint=str(champion_path), sha256=champion_hash,
                          iteration=base_receipt['iteration'], score=float(mean_score(protocol, baseline)),
                          profile=profile(champion / 'heldout', base_receipt))}
    best = 'V1.2'
    for stage in stages:
        if not (stage / 'score.json').is_file():
            raise ValueError(f'Missing ranked score for {stage.name}')
        receipt = read(stage / 'score.json')
        expected, path = (stage / 'endpoint.sha256').read_text().split(maxsplit=1)
        checkpoint = Path(path.strip())
        assert sha(checkpoint) == expected
        rows, evidence = ledger(arena, protocol, stage / 'heldout', expected)
        result = compare(protocol, baseline, rows)
        assert result == receipt['paired'] and evidence['iteration'] == receipt['candidate']['iteration']
        data = models[stage.name] = dict(checkpoint=str(checkpoint), sha256=expected, iteration=evidence['iteration'],
                                        score=receipt['candidate']['hsrl_score'],
                                        rank_counts=receipt['candidate']['rank_counts'],
                                        paired=result, profile=profile(stage / 'heldout', evidence),
                                        training=training(stage, evidence['iteration']))
        for name, mech in (('no_mech', False), ('mech', True)):
            left, right = ([row for row in cohort if bool(row['lobby'] & 16) == mech] for cohort in (baseline, rows))
            data[name] = dict(paired=compare(protocol, left, right),
                              placements=Counter(r['rank'] for r in right),
                              baseline_placements=Counter(r['rank'] for r in left))
        if data['paired']['promotion_supported'] and data['score'] > models[best]['score']:
            best = stage.name
    publish(root / 'final-analysis.json', dict(best=best, models=models))
    publish(root / 'best-validated.json', dict(best=best, **{key: models[best][key]
            for key in ('checkpoint', 'sha256', 'iteration', 'score')},
            protocol_sha256=sha(stages[0] / '37.2-hsrl-score.json')))
    print(best, models[best]['iteration'], models[best]['score'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'arena', 'champion'):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
