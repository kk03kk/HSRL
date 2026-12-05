"""Read-only economy and policy diagnostics for a completed temperature trial."""

from collections import Counter, defaultdict
from importlib.machinery import SourceFileLoader
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
import taverngym as tg
from taverngym._core import WarbandBank

from economy_metrics import rollout_economy
from evaluate import runner, verify_runtime
from score import locked_assets, publish, read, rewards, sha
from train import FocalFields


def odds_suite(features, cards, legal, original, alternative, models):
    answer = {}
    for label, model in models.items():
        output = eco.survey.bot.model_output(model, *eco.survey.bot.inputs(
            features.copy(), cards.copy(), legal.copy()), 'bf16').logits.float().cpu().numpy()
        result = []
        for row, a, b, mask in zip(output, original, alternative, legal, strict=True):
            both = {}
            for t in (1., 1.16, 2.):
                p = np.exp(np.where(mask, (row.astype(np.float64) - row.max())/t, -np.inf))
                p /= p.sum()
                both[str(t)] = [float(p[a]), float(p[b])]
            result.append(dict(argmax=int(row.argmax()), odds=both))
        answer[label] = result
    return answer


def odds_on_forks(cases, models):
    arena = eco.arena([row['seed'] for row in cases]); cursor = np.zeros(len(cases), dtype=int)
    result = {}
    for _ in range(16000):
        indices, features, cards, legal = eco.opening.obs_rows(arena)
        actions = legal.argmax(axis=1)
        positions, ids, a, b = [], [], [], []
        for pos, idx in enumerate(map(int, indices)):
            case = cases[idx]; step = cursor[idx]; point = case['step']; event = case['event']
            if step < point:
                actions[pos] = case['prefix'][step]
            elif step == point:
                state = arena.state_json(idx).encode()
                digest = sha256(state + features[pos].tobytes()+cards[pos].tobytes()+legal[pos].tobytes()).hexdigest()
                assert digest == case['pairs'][0]['original']['proof']['sha256']
                alt = event.get('ship_action', eco.END)
                assert legal[pos,event['a']] and legal[pos,alt]
                positions.append(pos); ids.append(idx); a.append(event['a']); b.append(alt)
            cursor[idx] += 1
        if positions:
            odds = odds_suite(features[positions],cards[positions],legal[positions],a,b,models)
            for j, idx in enumerate(ids):
                r = cases[idx]
                result[idx] = dict(label=r['label'], seed=r['seed'], turn=r['event']['t'], armor=r['event']['ar'],
                                   original=a[j], alternative=b[j], by_model={label: arr[j] for label,arr in odds.items()})
        if len(result) == len(cases):
            return list(result.values())
        assert len(indices) > 0 and legal[np.arange(len(indices)),actions].all()
        arena.step(actions.tolist())
    raise RuntimeError('Unreplayed economy cases')


def opening_odds(source, models):
    rows = [r for r in read(source)['rows'] if r['spell']['card']=='BG28_966']
    arena = eco.arena([r['seed'] for r in rows])
    fixed, unmatched = {}, {}
    for _ in range(40):
        ix, x, c, m = eco.opening.obs_rows(arena)
        acts = m.argmax(axis=1)
        positions, ids, a, b, pending = [], [], [], [], []
        for j, i in enumerate(map(int, ix)):
            row=rows[i]
            if i in fixed or i in unmatched:
                continue
            if not m[j, eco.END]:
                pending.append(j)
                continue
            hero = eco.survey.card(int(c[j, 0]))[1]
            expected = {action['action']: action for action in row['first']['rank']}
            legal = {eco.ACT[k] for k in np.flatnonzero(m[j])}
            if round(float(x[j, 0])*20) != 1 or round(float(x[j, 7])*10) != 3 or hero != row['first']['hero']:
                unmatched[i] = dict(seed=row['seed'], reason='opening hero, turn or gold differs', hero=hero)
                continue
            if legal != expected.keys() or any(
                any(eco.survey.buy_card(action, c[j], x[j])[key] != expected[action][key]
                    for key in ('card', 'price', 'health_cost'))
                for action in legal if action.startswith('Buy(')
            ):
                unmatched[i] = dict(seed=row['seed'], reason='opening legal actions or shop differ', hero=hero)
                continue
            positions.append(j)
            ids.append(i)
            a.append(eco.ACT.index(row['first']['action']))
            b.append(eco.ACT.index(row['spell']['action']))
        if positions:
            odds=odds_suite(x[positions],c[positions],m[positions],a,b,models)
            for j,i in enumerate(ids):
                fixed[i]=dict(label='apple_first_t1',seed=rows[i]['seed'],turn=1,original=a[j],alternative=b[j],
                              by_model={label: arr[j] for label,arr in odds.items()})
        if len(fixed) + len(unmatched) == len(rows):
            assert fixed, unmatched
            return list(fixed.values()), list(unmatched.values())
        if pending:
            args = eco.survey.bot.inputs(x[pending], c[pending], m[pending])
            acts[pending] = eco.survey.bot.model_output(models['before'], *args, 'bf16').logits.argmax(1).cpu().numpy()
        assert m[np.arange(len(ix)),acts].all()
        arena.step(acts.tolist())
    raise RuntimeError('Unreplayed apple states')


def natural_panel(model, seeds):
    eco.survey.model = model
    counts, by_game, t1, placements = Counter(), Counter(), Counter(), Counter()
    for start in range(0,len(seeds),256):
        for seed, trail, rank in eco.survey_panel(seeds[start:start+256]):
            stats, _ = eco.categorise(seed,trail,rank)
            counts.update(stats); by_game.update(stats.keys()); placements[rank]+=1
            first = [(e['a'],e.get('card')) for e in trail if e['t']==1]
            shipped = next((i for i,(a,c) in enumerate(first) if a in eco.BUYS and c=='PRE15_136260'),None)
            apple = next((i for i,(a,c) in enumerate(first) if a in eco.PLAYS and c=='BG28_966'),None)
            if shipped is not None:
                t1['crew_bought'] += 1
            if apple is not None:
                t1['apple_cast'] += 1
            if shipped is not None and apple is not None:
                t1['apple_then_crew' if apple < shipped else 'crew_then_apple'] += 1
    return dict(games=len(seeds), counts=counts, game_counts=by_game, apple_opening=t1, ranks=placements)


def frozen_rollouts(work, protocol, model, fields):
    audits=work.parent; night=audits/'37.2-firestone-night-20261203'
    sys.path.insert(0,str(night))
    from ppo_firestone_night import frozen_trainer
    trainer=frozen_trainer(night/'ppo_train.frozen.py',read(night/'37.2-firestone-night.json'),
                          read(audits/'37.2-reward-mainline-20261202/mean/inheritance.json'))
    trainer.UTILITY=rewards(protocol)
    result={}
    for temperature in (1.16,2.0):
        counters=defaultdict(Counter); total=0
        for i in range(4):
            seed=protocol['decision_review']['validation_seed_start']+600+i*256
            batch, metrics=trainer.sample(model,seed,256,256,8,'bf16',work/'diagnostic-rollout-failure.json',
                                          ('seven',), arena_factory=fields, temperature=temperature,
                                          generator=torch.Generator(device='cuda').manual_seed(188000+i))
            stats=rollout_economy(batch,model)
            for k, v in stats.items():
                if k != 'sample': counters[k].update(v)
            total+=metrics['decisions']
            del batch
        result[str(temperature)] = dict(games=1024,decisions=total,cases=counters)
    return result


if __name__=='__main__':
    work,out,reference=map(Path,sys.argv[1:4]); v6=work.parent/'37.2-firestone-v6-20261203'
    sys.path.insert(0,str(reference))
    eco=SourceFileLoader('economy',str(reference/'economy-audit.py')).load_module()
    protocol=read(work/'37.2-hsrl-score.json')
    qualification=read(work/'focal-parity.json')
    assert qualification['v6_engine']==protocol['arena']['engine'] and qualification['focal_trajectory_identical']
    verify_runtime(work, dict(protocol['arena'], engine=qualification['engine'], wheel_sha256=qualification['wheel_sha256']))
    _,train,_=locked_assets(v6,protocol); assert sha(train['bank'])==train['sha256']
    old=read(work.parent/'37.2-firestone-night-20261203/endpoint.json')
    candidate=work/'training/latest.pt'; expected=(work/'endpoint.sha256').read_text().split()[0]
    assert sha(old['checkpoint'])==protocol['baseline']['checkpoint_sha256'] and sha(candidate)==expected
    torch.set_num_threads(4); torch.set_float32_matmul_precision('highest'); torch.use_deterministic_algorithms(True)
    eco.survey.bot=runner(v6); eco.protocol=protocol; eco.bank=WarbandBank(train['bank'])
    models={k:eco.survey.bot.load_model(str(p))[0] for k,p in [('before', old['checkpoint']),('after',candidate)]}
    eco.survey.model = models['before']
    cases=[r for part in ('discovery','validation') for r in read(reference/f'economy-branches-{part}.json')['cases']]
    with torch.inference_mode():
        if out.exists():
            result=read(out)
            assert result['candidate_sha256']==expected and len(result['same_state_odds'])>=len(cases)
            print('Reusing verified paired policy odds',len(result['same_state_odds']),flush=True)
        else:
            odds=[]
            for i in range(0,len(cases),80): odds.extend(odds_on_forks(cases[i:i+80],models))
            apple_odds, unmatched = opening_odds(reference/'t1-two-plus-one.json',models)
            odds.extend(apple_odds)
            result=dict(candidate_sha256=expected,same_state_odds=odds,unmatched_apple_openings=unmatched)
            publish(out,result)
            print('Completed paired policy odds',len(odds),flush=True)
        fields=FocalFields(v6/'banks/train-arena.json')
        assert fields.identity['seven']['bank_sha256']==train['sha256']
        result['frozen_exploration']=frozen_rollouts(work,protocol,models['before'],fields)
        publish(out,result)
        print('Completed frozen sampling reference',flush=True)
        start=protocol['decision_review']['validation_seed_start']+3600
        seeds=list(range(start,start+512))
        eco.arena=lambda seeds: fields(seeds,'seven',8)
        result['native_greedy']={label:natural_panel(model,seeds) for label,model in models.items()}
        publish(out,result)
        print('Completed paired natural behavior survey',flush=True)
