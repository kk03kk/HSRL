"""Capture disjoint natural states and ordinary replay decisions for armor lessons."""

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import taverngym as tg
import torch
from taverngym._core import WarbandBank

from score import sha


CHAMPION_SHA = 'c518fe529807e3cf26b80b8fb67b8d1efbc4b65ca8f6f4ba04f32b2dd9ded132'


def capture(arena, specs, dataset, model):
    steps = np.zeros(len(specs), dtype=np.int32)
    saved = set()
    while True:
        ids, raw_features, raw_cards, raw_mask = arena.observe()
        indices = np.frombuffer(ids, '<u4')
        if not len(indices):
            break
        features = np.frombuffer(raw_features, '<f4').reshape(len(indices), tg.OBS_FLOATS)
        cards = np.frombuffer(raw_cards, '<i4').reshape(len(indices), tg.OBS_CARDS)
        mask = np.frombuffer(raw_mask, 'u1').reshape(len(indices), tg.N_ACTIONS)
        multi = mask.sum(axis=1) > 1
        actions = mask.argmax(axis=1)
        selected = np.flatnonzero(multi)
        if len(selected):
            x, c, m = (torch.from_numpy(a[selected]).cuda() for a in (features, cards, mask))
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                actions[selected] = model(x, c, m).logits.argmax(dim=1).cpu().numpy()
        for i in selected:
            ix = int(indices[i])
            turn = int(round(float(features[i, 0]) * 20))
            step = int(steps[ix])
            scheduled = (3 + ix % 7, 5 + (ix * 3) % 9)
            if turn in scheduled and (ix, turn) not in saved and step % 3 == (ix % 3):
                dataset['states'].write(arena.state_json(ix) + '\n')
                saved.add((ix, turn))
            if step % 47 == ix % 47:
                dataset['x'].append(features[i].copy())
                dataset['c'].append(cards[i].copy())
                dataset['m'].append(mask[i].copy())
        assert mask[np.arange(len(indices)), actions].all()
        steps[indices] += 1
        arena.step(actions.tolist())
    assert len(json.loads(arena.results())) == len(specs)
    return len(saved)


def main(args):
    sys.path.insert(0, str(args.v6.resolve()))
    import v4_evaluate as runner

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    assert sha(args.checkpoint) == CHAMPION_SHA
    model, (iteration, _) = runner.load_model(str(args.checkpoint))
    assert iteration == 2424
    # Different seed block from the high-pressure evaluation and every training run.
    first = 3722587494100000000 + args.shard * 1000000
    seeds = list(range(first, first + 192))
    specs = [dict(seed=s, seat=s % 8) for s in seeds]
    asset = runner.read(args.v6 / 'banks/train.json')
    assert sha(asset['bank']) == asset['sha256']
    arena = runner.BcArena.with_warbands(seeds, True, 8, WarbandBank(asset['bank']),
                                         7, 1, 0, 'board-replay-t1')
    with gzip.open(args.output / f'states-{args.shard}.jsonl.gz', 'wt', encoding='utf8', compresslevel=2) as stream:
        dataset = dict(states=stream, x=[], c=[], m=[])
        n = capture(arena, specs, dataset, model)
    np.savez_compressed(args.output / f'replay-{args.shard}.npz',
                        **{k: np.stack(dataset[k]) for k in ('x', 'c', 'm')})
    print(args.shard, 'natural states', n, 'ordinary replay decisions', len(dataset['x']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('v6', 'checkpoint', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('shard', type=int)
    main(parser.parse_args())
