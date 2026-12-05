"""Capture new natural champion donors to test richer late pressure."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import taverngym as tg
import torch
from taverngym._core import BcArena

from panel import CHAMPION_SHA, publish, read, sha


SEED_BASE = 3722587513600000000


def seed_manifest(directory):
    counts, specs = Counter(), [[], [], [], []]
    rules = tg.hsrl_config_json()
    for seed in range(SEED_BASE, SEED_BASE + 12000):
        lobby = json.loads(tg.Game(seed, rules).state_json())['lobby_races']
        slot = counts[lobby]
        if slot < len(specs):
            specs[slot].append(dict(seed=seed, lobby=lobby, seat=seed%8))
            counts[lobby] += 1
        if all(len(s) == 252 for s in specs):
            publish(directory / 'source-seeds.json', specs)
            return
    raise ValueError('Donor manifest does not cover every lobby')


def capture(args):
    sys.path.insert(0, str(args.v6.resolve()))
    import v4_evaluate as runner

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    assert sha(args.checkpoint)==CHAMPION_SHA
    net,(iteration,_) = runner.load_model(str(args.checkpoint))
    assert iteration==2424 and tg.build_info()['source_hash']=='0963576e72ab7c8a'
    specs = read(args.output/'source-seeds.json')[args.shard]
    arena = BcArena.capture([x['seed'] for x in specs],True,8)
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        while True:
            indices,xf,xc,xl = arena.observe()
            n = len(indices)//4
            if not n:
                break
            arrays = (np.frombuffer(xf,'<f4').reshape(n,tg.OBS_FLOATS),
                      np.frombuffer(xc,'<i4').reshape(n,tg.OBS_CARDS),
                      np.frombuffer(xl,'u1').reshape(n,tg.N_ACTIONS))
            mask = arrays[2]
            multi = mask.sum(1)>1
            actions = mask.argmax(1)
            if multi.any():
                obs = tuple(torch.from_numpy(x[multi]).cuda() for x in arrays)
                actions[multi] = net(*obs).logits.argmax(1).cpu().numpy()
            assert mask[np.arange(n),actions].all()
            arena.step(actions.tolist())
    rows = json.loads(arena.results())
    tracks = json.loads(arena.take_tracks())
    assert len(rows)==len(tracks)==252
    target = args.output/f'donors-{args.shard}.jsonl.gz'
    partial = target.with_suffix('.partial')
    length = Counter()
    with gzip.open(partial,'wt',encoding='utf8',compresslevel=2) as f:
        for spec,row,track in zip(specs,rows,tracks,strict=True):
            assert all(row[k] == v for k,v in spec.items()) and track['seed']==spec['seed'] and track['lobby']==spec['lobby']
            assert list(range(1,len(track['frames'])+1))==[p['turn'] for p in track['frames']]
            length[len(track['frames'])] += 1
            track.update(rank=row['rank'], budget_turns=row['budget_turns'], source='ppo-2424-live-teachers')
            f.write(json.dumps(track,separators=(',',':'))+'\n')
    partial.replace(target)
    print(args.shard, target.stat().st_size,dict(sorted(length.items())),sha(target),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('v6','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('checkpoint',type=Path,nargs='?')
    parser.add_argument('shard',type=int,nargs='?')
    args=parser.parse_args()
    if args.shard is None:
        seed_manifest(args.output)
    else:
        capture(args)
