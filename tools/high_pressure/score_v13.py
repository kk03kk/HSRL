"""Score V1.3 on its fixed panel and estimate paired uncertainty by lobby."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random

from evaluate_v13 import read, sha


def load_shard(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        return json.load(stream)


def load_panel(directory, seeds, release, *, baseline):
    field, spec = release['arena'], release['evaluation']
    fixed = dict(engine=field['engine'], seed_manifest=spec['seed_manifest_sha256'],
                 bank=field['holdout_bank_sha256'], ghost_policy=field['ghost_policy'])
    if baseline:
        source = directory.parent / spec['baseline_receipt']
        assert sha(source) == spec['baseline_receipt_sha256']
        archived = read(source)['shard_sha256']
    shard_size = spec['shard_size']
    results = []
    common_identity = None
    for start in range(0, len(seeds), shard_size):
        path = directory / f'shard-{start // shard_size}.json.gz'
        if baseline:
            assert sha(path) == archived[path.name]
        data = load_shard(path)
        ident = data['identity']
        assert all(ident[k] == v for k, v in fixed.items()), path
        if baseline:
            assert ident['policy'] == release['policy']['sha256'] and ident['iteration'] == release['iteration']
            rows = data['curve']['rows']
        else:
            assert ident['wheel_sha256'] == field['wheel_sha256']
            rows = data['rows']
        assert common_identity is None or ident == common_identity
        common_identity = ident
        for row, seed in zip(rows, seeds[start:start + shard_size], strict=True):
            assert all(row[k] == seed[k] for k in ('seed', 'seat', 'lobby'))
            assert type(row['rank']) is int and 1 <= row['rank'] <= 8
            results.append(row['rank'])
    return results, common_identity


def describe(ranks, rewards):
    counts = Counter(ranks)
    return dict(games=len(ranks), ranks=[counts[n] for n in range(1, 9)],
                hsrl_score=sum(rewards[r - 1] for r in ranks) / (10 * len(ranks)),
                mean_placement=sum(ranks) / len(ranks))


def paired_interval(clusters, resamples, seed):
    """Resample lobbies with all their games and preserve game weights."""
    blocks = [tuple((sum(clusters[k]), len(clusters[k]))) for k in sorted(clusters)]
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        picks = rng.choices(blocks, k=len(blocks))
        points = sum(block[0] for block in picks)
        games = sum(block[1] for block in picks)
        draws.append(points / (10 * games))
    draws.sort()
    last = len(draws) - 1
    return [draws[round(last * p)] for p in (.025, .975)]


def main(project, candidate):
    release = read(project / 'deploy/37.2-v1.3.json')
    spec = release['evaluation']
    runtime = project / release['arena']['runtime']
    seed_file = runtime / spec['seed_manifest']
    assert sha(seed_file) == spec['seed_manifest_sha256']
    seeds = read(seed_file)
    assert len(seeds) == len({row['seed'] for row in seeds}) == spec['games']
    assert len({row['lobby'] for row in seeds}) == spec['lobbies']
    rewards = spec['placement_reward_tenths']
    base, identity = load_panel(runtime / 'evaluation', seeds, release, baseline=True)
    report = dict(baseline=describe(base, rewards), baseline_identity=identity)
    assert report['baseline']['ranks'] == spec['baseline_ranks']
    assert report['baseline']['hsrl_score'] == spec['baseline_hsrl_score']
    if candidate:
        ranks, identity = load_panel(candidate, seeds, release, baseline=False)
        clusters = defaultdict(list)
        for s, before, after in zip(seeds, base, ranks, strict=True):
            clusters[s['lobby']].append(rewards[after - 1] - rewards[before - 1])
        settings = spec['paired_bootstrap']
        low, high = paired_interval(clusters, settings['resamples'], settings['seed'])
        report.update(candidate=describe(ranks, rewards), candidate_identity=identity,
                      delta=sum(map(sum, clusters.values())) / (10 * len(seeds)),
                      paired_95pct_ci=[low, high], promotion_pass=low > 0)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('--candidate', type=Path)
    main(**vars(parser.parse_args()))
