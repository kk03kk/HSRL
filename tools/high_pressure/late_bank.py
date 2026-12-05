"""Create a late-pressure candidate with a measured fraction of new natural donors."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

from build_bank import board_power, boost, levels, percentiles, publish, read


RAMP = (0,0,0,0,0,0,0,0,0,0,90,270,460,560,600,620,620,620,620,620)


def choose_sources(capture, build_v6, forbidden):
    chosen = defaultdict(list)
    for f in sorted(capture.glob('donors-*.jsonl.gz')):
        with gzip.open(f,'rt',encoding='utf8') as stream:
            for line in stream:
                row=json.loads(line)
                seed = str(row['seed'])
                assert seed not in forbidden
                forbidden.add(seed)
                original=row['frames'][:20]
                if len(original) < 13 or row['rank'] > 3 or row['budget_turns'] > 1:
                    continue
                try:
                    frames=[build_v6.source_frame(f['player']) for f in original]
                except ValueError:
                    continue
                if not frames[-1]['board']:
                    continue
                board=frames[-1]['board']
                races=Counter(m['races'] for m in board if m['races'] and m['races'].bit_count()==1)
                tag=races.most_common(1)[0][0] if races else 0
                tail=len(frames)
                power=board_power(frames[min(13,tail)-1])
                if power < 300:
                    continue
                chosen[row['lobby']].append((tag,tail,power,row['seed'],frames))
    new_rows=[]
    for lobby, group in sorted(chosen.items()):
        ordered=sorted(group,key=lambda s:(-s[1],-s[2],s[3]))
        first=ordered[0]
        diverse=next((r for r in ordered[1:] if r[0]!=first[0]),None)
        for tag,tail,_,seed,frames in (first,diverse) if diverse else (first,):
            last=frames[-1]
            frames.extend(build_v6.extend(last,t,tail) for t in range(tail+1,21))
            new_rows.append(({'lobby':lobby,'seed':seed,'frames':frames},tail,tag))
    return new_rows


def main(args):
    spec=spec_from_file_location('v6_projection',args.v6_builder)
    build_v6=module_from_spec(spec)
    spec.loader.exec_module(build_v6)
    parent=read(args.v6/'banks/train.json')
    holdout=read(args.v6/'banks/holdout.json')
    forbidden=set(parent['anchors']) | set(holdout['anchors'])
    forbidden.update(str(s['seed']) for s in read(args.v6/'bank-seeds.json'))
    new=choose_sources(args.capture, build_v6, forbidden)
    assert len(new)>=200
    anchors=dict(parent['anchors'])
    for row,tail,_ in new:
        anchors[str(row['seed'])]=[row['lobby'],'ppo-2424-live-teachers',tail]
    multiplier=levels(anchors)
    power=defaultdict(list)
    source_sha,output_sha=sha256(),sha256()
    directory=args.output.resolve()/'banks'
    directory.mkdir(parents=True,exist_ok=True)
    bank=directory/'train.jsonl'
    part=bank.with_suffix('.partial')
    if bank.exists():
        raise FileExistsError(bank)
    with open(parent['bank'],'rb') as f, part.open('wb') as out:
        header=f.readline()
        def emit(line):
            output_sha.update(line)
            out.write(line)
        def transform(row):
            strength=multiplier[str(row['seed'])]
            for t,frame in enumerate(row['frames']):
                # Fresh champion trajectories are the natural pressure arm. Only old
                # v6 trajectories need additional size calibration here.
                if str(row['seed']) in parent['anchors']:
                    boost(frame,RAMP[t],strength)
                power[t+1].append(board_power(frame))
            emit((json.dumps(row,separators=(',',':'))+'\n').encode())
        source_sha.update(header)
        emit(header)
        for raw in f:
            source_sha.update(raw)
            transform(json.loads(raw))
        for row,_,_ in new:
            transform(row)
    assert source_sha.hexdigest()==parent['sha256']
    part.replace(bank)
    publish(directory/'train.json',dict(parent, anchors=anchors,tracks=len(anchors),bank=str(bank),
            sha256=output_sha.hexdigest(),source_sha256=source_sha.hexdigest(),
            protected_holdout_sha256=holdout['sha256'],natural_added=len(new),
            added_final_turn=dict(Counter(t for _,t,_ in new)),added_races=dict(Counter(a for _,_,a in new)),
            pressure_per_mille=RAMP,turns={t:dict(n=len(v), q=percentiles(v),
                      synthetic=sum(t>x[2] for x in anchors.values())) for t,v in power.items()}))
    publish(directory/'train-arena.json',{'seven':dict(bank=str(bank),mixed=True,seats=7,
             start=1,level=0,mode='board-replay-t1')})
    print(len(anchors),len(new),output_sha.hexdigest(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('v6','v6_builder','capture','output'):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
