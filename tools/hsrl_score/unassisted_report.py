"""Check which teaching behaviors survive PPO after all guidance is removed."""

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch
from taverngym._core import WarbandBank

from coach_chains import play as play_chain, score as score_case
from coach_data import Curriculum, pair_sources
from coach_panel import play as play_panel
from economic_coach import load
from score import compare, publish, read, sha, tenths


def checkpoint(path):
    digest, filename = (path / 'endpoint.sha256').read_text().split(maxsplit=1)
    target = Path(filename.strip())
    if sha(target) != digest:
        raise ValueError(f'Checkpoint digest differs from the training endpoint: {target}')
    return target, digest


def main(args):
    sys.path.insert(0, str(args.v6))
    import v4_evaluate as runner

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    root = args.root
    protocol = read(root / 'phase-a/37.2-hsrl-score.json')
    baseline, baseline_hash = checkpoint(args.champion)
    # The learned scope is used to count opportunities only. None of the three
    # evaluated models is wrapped, including the incumbent.
    detector = load(baseline, args.armor, root / 'teaching/economic-coach.pt')
    library = read(args.v6 / 'banks/train.json')
    assert sha(library['bank']) == library['sha256'] == protocol['arena']['train_bank_sha256']
    bank = WarbandBank(library['bank'])
    specs = read(args.manifest)
    heldout = {x['seed'] for x in read(args.v6 / protocol['evaluation']['seed_manifest'])}
    assert not heldout.intersection(s['seed'] for group in specs for s in group)

    curriculum = Curriculum(args.cases)
    template = curriculum.sources['v1.2-t3-whelp-crew-sprout']
    with gzip.open(args.source / 'states-1.jsonl.gz', 'rt', encoding='utf8') as stream:
        cases = list(pair_sources(list(map(json.loads,stream)), template['players'][0], np.random.default_rng(60153)))
    assert len(cases) == 7
    brann = np.load(args.brann)
    observations = tuple(brann[k] for k in ('x', 'c', 'm'))
    cases_by_stage, results = {}, {}
    for label, (path, digest) in [('V1.2', (baseline, baseline_hash)),
                                  *((label, checkpoint(root / label)) for label in ('phase-a','phase-b'))]:
        core, (iteration, _) = runner.load_model(str(path))
        chain = [play_chain(core,s,i,curriculum.ids['crew'],curriculum.ids['whelp']) for s,i in cases]
        logits = score_case(core, observations)
        rows, summaries = [], []
        for group in specs:
            games, summary = play_panel(runner, group, core, bank, detector, fine_economy=True)
            for row in games:
                row['score_tenths'] = tenths(protocol, row['rank'])
            rows.extend(games)
            summaries.append(summary)
        results[label] = dict(checkpoint_sha256=digest, iteration=iteration, bare_policy=True, telemetry=summaries,
                              conditioned_t3=dict(n=len(chain), completed=sum(r['complete'] for r in chain),
                                                  median_crew_start_p2=float(np.median([r['start_p2'] for r in chain]))),
                              brann_archive_p2=float((logits/2).softmax(0)[int(brann['action'])]))
        cases_by_stage[label] = rows
        if label != 'V1.2':
            results[label]['paired_dev'] = compare(protocol, cases_by_stage['V1.2'], rows)
        print(label, results[label], flush=True)
        runner.load_model.cache_clear()
    publish(root / 'unassisted-economy.json', dict(models=results, games_per_model=len(cases_by_stage['V1.2']),
                                                   dev_manifest_sha256=sha(args.manifest)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'v6', 'champion', 'manifest', 'armor', 'cases', 'source', 'brann'):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    main(parser.parse_args())
