"""Test the supervised armor candidate against its parent in unmodified v6 games."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import taverngym as tg
import torch
from taverngym._core import WarbandBank

from armor_capture import CHAMPION_SHA
from score import compare, publish, read, sha, tenths


def scout(runner, specs, model, bank):
    parent = runner.BcArena
    armor_card = 1 + next(c['cid'] for c in json.loads(tg.catalog_json()) if c['id'] == 'BG28_500')
    _, hand, _, _ = model.groups['hand']
    mask_ids = np.array([i for i in range(tg.N_ACTIONS)
                         if tg.action_name(i).startswith('Play {') and tg.action_name(i).endswith('pos: 0 }')])
    assert len(mask_ids) == hand.stop - hand.start
    encounters, uses = set(), set()

    class Arena:
        @staticmethod
        def with_warbands(*args):
            return Arena(parent.with_warbands(*args))

        def __init__(self, inner):
            self.inner = inner

        def observe(self):
            batch = self.inner.observe()
            indices = np.frombuffer(batch[0], '<u4')
            features = np.frombuffer(batch[1], '<f4').reshape(len(indices), tg.OBS_FLOATS)
            cards = np.frombuffer(batch[2], '<i4').reshape(len(indices), tg.OBS_CARDS)[:, hand]
            legal = np.frombuffer(batch[3], 'u1').reshape(len(indices), tg.N_ACTIONS)[:, mask_ids]
            # Observations reserve zero for padding and store the one-based card index.
            self.choices = []
            for i, j in zip(*np.nonzero((cards == armor_card) & legal), strict=True):
                seed = specs[indices[i]]['seed']
                turn = int(round(float(features[i,0]) * 20))
                armor = int(round(float(features[i,6]) * 20))
                key = seed, turn, armor
                self.choices.append((i, mask_ids[j], key))
                encounters.add(key)
            return batch

        def step(self, actions):
            for i, expected, key in self.choices:
                if actions[i] == expected:
                    uses.add(key)
            return self.inner.step(actions)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    runner.BcArena = Arena
    try:
        rows = runner.play(specs, model, bank, 'board-replay-t1')
    finally:
        runner.BcArena = parent
    by_armor = [(sum(low <= armor <= high for _,_,armor in values) for low,high in ((0,2),(3,4),(5,5),(6,999)))
                for values in (encounters, uses)]
    return rows, dict(encounters=list(by_armor[0]), uses=list(by_armor[1]), rank=Counter(r['rank'] for r in rows))


def main(args):
    sys.path.insert(0, str(args.v6.resolve()))
    import v4_evaluate as runner

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    assert sha(args.checkpoint) == CHAMPION_SHA
    assert tg.build_info()['source_hash'] == '0963576e72ab7c8a'
    receipt = read(args.output / 'armor-results.json')
    asset = read(args.v6 / 'banks/train.json')
    assert sha(asset['bank']) == asset['sha256']
    bank = WarbandBank(asset['bank'])
    before, _ = runner.load_model(str(args.checkpoint))
    if 'adapter_sha256' in receipt:
        from armor_adapter import make
        candidate = args.output / 'armor-residual.pt'
        assert sha(candidate) == receipt['adapter_sha256']
        after = make(args.checkpoint, candidate)
    else:
        candidate = args.output / 'armor-candidate.pt'
        assert sha(candidate) == receipt['candidate_sha256']
        after, _ = runner.load_model(str(candidate))
    protocol = read(args.protocol)
    raw, counts = [], []
    for specs in read(args.manifest):
        old, old_counts = scout(runner, specs, before, bank)
        new, new_counts = scout(runner, specs, after, bank)
        counts.append(dict(old=old_counts, new=new_counts))
        for arm in (old, new):
            for r in arm:
                r['score_tenths'] = tenths(protocol, r['rank'])
        raw.append((old,new))
    first, second = ([r for shard in raw for r in shard[i]] for i in range(2))
    result = dict(n=len(first), armor_bands=['0–2', '3–4', '5', '6+'], chunks=counts,
                  score=compare(protocol, first, second), seed_manifest_sha256=sha(args.manifest))
    publish(args.output / 'armor-natural.json', result)
    with gzip.open(args.output / 'armor-natural-rows.json.gz', 'wt', encoding='utf8') as f:
        json.dump(dict(parent=first, candidate=second), f, separators=(',', ':'))
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('v6', 'checkpoint', 'output', 'manifest', 'protocol'):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
