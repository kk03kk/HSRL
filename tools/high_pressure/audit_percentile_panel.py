"""Verify every install and score a same-seed evaluation of a linear-reward global curve."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from evaluate_global_curve import verify_curve


def mix(v):
    mask = (1 << 64) - 1
    v = ((v ^ (v >> 30)) * 0xbf58476d1ce4e5b9) & mask
    v = ((v ^ (v >> 27)) * 0x94d049bb133111eb) & mask
    return v ^ (v >> 31)


def check_draws(row, pools, ranks, ordered, powers):
    turns = defaultdict(list)
    for f in row['warband']['installed']:
        turns[f['turn']].append(f)
    focal = {f['turn'] for f in row['warband']['focal_combats']}
    previous, anchors, checks = {}, {}, Counter()
    finals = {f['turn']: f for f in row['warband'].get('curve_finales', [])}
    for t, frames in turns.items():
        alive = len(frames) + (t in focal)
        key = mix(row['seed'] ^ (t << 32) ^ 0x534853524c424f41)
        bag = list(pools[t])
        used = set()
        for i, f in enumerate(frames):
            j = mix(key ^ 0x543132474c4f4241 ^ i) % len(bag)
            ordinary = bag[j]
            bag[j] = bag[-1]
            bag.pop()
            seat, donor = f['seat'], f['donor']
            if t in finals:
                detail = finals[t]
                eligible = [d for d in pools[t] if powers[t,d]*100 >= detail['previous_power']*95]
                assert bool(eligible) != detail['frozen']
                if eligible:
                    cost = lambda d: max(0,abs(ranks[t,d]-detail['anchor_rank'])-50)
                    assert cost(donor) == min(map(cost,eligible))
                checks['duel'] += 1
            elif alive in (3,4):
                anchor = anchors.setdefault(seat,ranks[previous.get(seat,(t,ordinary))])
                target = max(0,min(1000,anchor + mix(row['seed'] ^ (t<<32) ^ seat)%51-25))
                available = (d for d in ordered[t] if d not in used)
                expected = min(available,key=lambda d:abs(ranks[t,d]-target))
                assert donor == expected and f['source_turn']==t
                checks[f'alive_{alive}'] += 1
                checks['max_anchor_distance_permille']=max(checks['max_anchor_distance_permille'],abs(ranks[t,donor]-anchor))
            else:
                assert donor == ordinary and f['source_turn']==t
                checks['ordinary'] += 1
            used.add(donor)
            previous[seat]=(f['source_turn'],donor)
            if t >= 21:
                checks['T21plus_installs'] += 1
                checks['T21plus_finales'] += t in finals
    return checks


def read(path):
    return json.loads(path.read_bytes())


def summarize(ranks):
    return dict(n=len(ranks),ranks=np.bincount(ranks,minlength=9)[1:].tolist(),mean_rank=ranks.mean(),
                first=np.mean(ranks==1),top2=np.mean(ranks<=2),top4=np.mean(ranks<=4),bottom2=np.mean(ranks>=7),
                linear_score=np.mean((9-2*ranks)/7))


def audit(work, baseline):
    release=read(work/'37.2-v3.2.json')
    e,arena=release['evaluation'],release['arena']
    weights=[(9-2*r)/7 for r in range(1,9)]
    assert e['score_weights']==release['train_reward']==weights
    seeds=read(work/'seeds.json')
    assert len(set(seeds))==len(seeds)==3000
    m=read(work/'pools/manifest.json')['splits']['holdout']['turns']
    meta={(int(t),x['seed']):x for t,v in m.items() for x in v['provenance']}
    pools={int(t):[x['seed'] for x in v['provenance']] for t,v in m.items()}
    powers={k:v['power'] for k,v in meta.items()}
    ordered={t:sorted(v,key=lambda d:(powers[t,d],d)) for t,v in pools.items()}
    ranks={(t,d):(2*i+1)*1000//(2*len(v)) for t,v in ordered.items() for i,d in enumerate(v)}
    all_checks=Counter(); all_verify=Counter(); reach=Counter(); old_reach=Counter(); combats=defaultdict(Counter)
    duels=defaultdict(Counter); original_duels=defaultdict(Counter)
    games=[]; panels=[]; seats=defaultdict(list)
    for i in range(100):
        path=f'candidate-{i}.json.gz'
        def shard(folder):
            with gzip.open(folder/path,'rt') as f:return json.load(f)
        new,old=shard(work/'panel'),shard(baseline)
        assert new['policy_sha256']==old['policy_sha256']==release['policy']['sha256']
        assert new['seed_manifest']==old['seed_manifest']==e['seeds_sha256'] and new['precision']==old['precision']==e['inference']
        assert new['engine']==arena['engine'] and new['bank']==arena['holdout_bank_sha256']
        assert old['engine']=='87386b3ae3962185' and old['bank']=='41fd1b97593e29676b0a223dbcab5fd7ee31cba452886f44dd2c0f22c17293e5'
        rows=new['rows']
        assert [r['seed'] for r in rows]==seeds[i*30:i*30+30]
        checks=verify_curve(rows,meta,arena['ranges'],finale_rank_lock=True)
        all_verify.update(checks)
        for r,b in zip(rows,old['rows'],strict=True):
            assert (r['seed'],r['seat'],r['lobby'])==(b['seed'],b['seat'],b['lobby'])
            assert r['seat']==r['seed']%8 and r['lobby'].bit_count()==5 and 1<=r['rank']<=8
            assert r['placement_reward']==weights[r['rank']-1]
            inst=check_draws(r,pools,ranks,ordered,powers)
            maximum=inst.pop('max_anchor_distance_permille',0)
            all_checks.update(inst)
            all_checks['max_anchor_distance_permille']=max(all_checks['max_anchor_distance_permille'],maximum)
            reached={f['turn'] for f in r['rounds']}
            reach.update(reached)
            old_reach.update({f['turn'] for f in b['rounds']})
            for game,dest in [(r,duels),(b,original_duels)]:
                by_turn={f['turn']:f for f in game['warband']['focal_combats']}
                for f in game['warband'].get('curve_finales',[]):
                    battle=by_turn[f['turn']]
                    assert battle['opponent']==f['seat']
                    dest[f['turn']][battle['outcome']]+=1
            for f in r['warband']['focal_combats']:
                if f['turn'] in reached and f['opponent'] is not None:
                    combats[f['turn']][f['outcome']]+=1
            games.append((r['lobby'],b['rank'],r['rank']))
            seats[r['seat']].append(r['rank'])
        panels.append(dict(index=i,**summarize(np.array([r['rank'] for r in rows]))))
    table=np.array(games);results={}
    for name,subset in [('all',table),('mech',table[(table[:,0]&16)>0]),('no_mech',table[(table[:,0]&16)==0])]:
        lobby,old,new=subset.T
        ids,inverse=np.unique(lobby,return_inverse=True)
        sums=np.bincount(inverse,weights=2*(old-new)/7);counts=np.bincount(inverse)
        rng=np.random.default_rng(37219045);sample=rng.integers(len(ids),size=(6000,len(ids)))
        boot=sums[sample].sum(axis=1)/counts[sample].sum(axis=1)
        results[name]=dict(lobbies=len(ids),original=summarize(old),new=summarize(new),
                           difference=sums.sum()/len(new),ci95=np.quantile(boot,[.025,.975]).tolist())
    assert results['all']['lobbies']==252
    by_lobby={int(l):summarize(table[table[:,0]==l,2]) for l in np.unique(table[:,0])}
    return dict(performance=results, panels=panels, lobbies=by_lobby,
                seats={s:summarize(np.array(v)) for s,v in seats.items()},
                mechanisms=all_checks, replay=all_verify, reached=reach, original_reached=old_reach,
                duels=duels, original_duels=original_duels, combats=combats)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('original_panel',type=Path)
    args=p.parse_args()
    result=audit(args.work,args.original_panel)
    (args.work/'assessment.json').write_text(json.dumps(result,indent=2)+'\n')
