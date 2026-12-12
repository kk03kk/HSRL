"""Recalibrate separated V3 board donors from pooled turn-level Firestone power samples."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from build_global_curve import digest, power, scaled


def targets(samples, turn, ranks):
    if turn <= 15:
        low = .2 if turn <= 3 else .4
        return np.quantile(samples[str(turn)], low + (.8-low)*ranks)
    percentiles = np.linspace(.4, .8, 5)
    q13, q14, q15 = [np.quantile(samples[str(t)], percentiles) for t in (13, 14, 15)]
    n = turn-15
    growth = q15-q14
    acceleration = growth-(q14-q13)
    anchors = q15 + n*growth + (n-1+2.**-n)*acceleration
    assert np.all(np.diff(anchors)>0)
    # Inside each quartile preserve its empirical T15 density.
    return np.interp(np.quantile(samples['15'], .4+.4*ranks), q15, anchors)


def build(old, human, output):
    samples = json.loads(human.read_bytes())
    manifest = json.loads((old/'manifest.json').read_bytes())
    assert sum(len(v) for v in samples.values()) == 14716
    output.mkdir(parents=True, exist_ok=True)
    bounds = [np.rint(targets(samples,t,np.array([0.,1.]))).astype(int).tolist() for t in range(1,101)]
    result = dict(ranges=bounds, samples_sha256=digest(human), parent_manifest=digest(old/'manifest.json'), splits={})
    for split in ('train','holdout'):
        path = old / f'{split}.jsonl'
        assert digest(path) == manifest['splits'][split]['sha256']
        groups = defaultdict(list)
        latest = {}
        with path.open(encoding='utf8') as f:
            header = json.loads(next(f))
            for line in f:
                row = json.loads(line)
                groups[row['turn']].append(row)
                if row['turn'] >= 16:
                    latest[row['seed']] = row
        # A fixed, same-split set of late donors gives enough resolution even at T100.
        tail = sorted(latest.values(), key=lambda r:sha256(str(r['seed']).encode()).digest())[:129]
        assert len(tail)==129
        origins = {(int(t),r['seed']):r for t,v in manifest['splits'][split]['turns'].items() for r in v['provenance']}
        header['ranges'] = bounds
        assert header['finale_rank_lock']
        out = output / path.name
        turns = {}
        with out.open('w',encoding='utf8',newline='\n') as f:
            def emit(row):
                print(json.dumps(row,separators=(',',':')),file=f)
            emit(header)
            for turn in range(1,101):
                donors = sorted(groups[turn] if turn<18 else tail,key=lambda r:(power(r['board']),r['seed']))
                curve = np.rint(targets(samples,turn,np.linspace(0,1,len(donors)))).astype(int)
                metadata = []
                for donor,v in zip(donors,curve,strict=True):
                    target=int(v)
                    positive=sum((m['atk']>0)+(m['hp']>0) for m in donor['board'])
                    assert target>=positive,(split,turn,target,positive)
                    frame = scaled(donor,target)
                    emit(dict(turn=turn,seed=donor['seed'],**frame))
                    origin=origins[donor['turn'],donor['seed']]
                    metadata.append(dict(seed=donor['seed'], donor_turn=donor['turn'], lobby=origin['lobby'],
                                         power=target, source=origin['source']))
                turns[turn]=dict(n=len(metadata),provenance=metadata)
        result['splits'][split]=dict(path=out.name,sha256=digest(out),turns=turns)
    (output/'manifest.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('original','human','output'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    build(args.original,args.human,args.output)
