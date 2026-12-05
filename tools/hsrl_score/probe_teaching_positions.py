"""Compare frozen checkpoints on the same archived economy positions."""

import argparse
import copy
import json
from pathlib import Path
from math import prod

import numpy as np
import torch
import taverngym as tg
from taverngym.ppo_train import EntityPolicy, MODEL

from score import publish, read, sha


def policy(path, expected):
    if sha(path)!=expected:
        raise ValueError(f'Unexpected checkpoint digest: {path}')
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = EntityPolicy(**MODEL).eval()
    model.load_state_dict(ckpt['model'], strict=True)
    return model,ckpt['iteration']


@torch.inference_mode()
def odds(models, game, seat, names):
    f,c = game.observe(seat)
    m = np.frombuffer(game.legal_mask(seat), 'u1').astype(bool)
    features = torch.from_numpy(np.frombuffer(f, '<f4').copy()[None])
    cards = torch.from_numpy(np.frombuffer(c, '<i4').copy()[None])
    allowed = torch.from_numpy(m[None])
    data = {}
    for key,(model,_) in models.items():
        with torch.autocast('cpu', dtype=torch.bfloat16):
            logits = model(features,cards,allowed).logits[0].double().masked_fill(~allowed[0], -torch.inf)
        p1,p2 = [torch.softmax(logits/t, dim=0) for t in (1,2)]
        data[key] = sorted((dict(action=names[i],logit=float(logits[i]),p1=float(p1[i]),p2=float(p2[i]))
                            for i in np.flatnonzero(m)), key=lambda row:-row['logit'])
    return data


def probe(models, state, seat, names, route=()):
    game = tg.Game.from_json(json.dumps(state))
    first = odds(models,game,seat,names)
    steps = []
    for action in route:
        options=(action,) if isinstance(action,str) else action
        rows = first if not steps else odds(models,game,seat,names)
        matches={label:[r for r in ranked if r['action'] in options] for label,ranked in rows.items()}
        if any(len(legal)!=len(options) for legal in matches.values()):
            raise ValueError(f'Archived continuation options became unavailable: {options}')
        steps.append(dict(actions=options,models={label:dict(p2=sum(r['p2'] for r in legal),options=legal)
                                                  for label,legal in matches.items()}))
        # The only multi-action group is the final choice between identical
        # stocked copies of Whelp. Use one representative to show the result.
        game.step(seat,names.index(options[0]))
    me=json.loads(game.view(seat))['me']
    return dict(seed=state['seed'],turn=state['turn'],seat=seat,first=first,steps=steps,
                after_route=dict(gold=me['gold'],board=[dict(card=m['id'],attack=m['atk'],health=m['hp']) for m in me['board']]),
                route_p2={label:prod(step['models'][label]['p2'] for step in steps) for label in models} if steps else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('incumbent', type=Path)
    parser.add_argument('incumbent_sha')
    parser.add_argument('candidate', type=Path)
    parser.add_argument('candidate_sha')
    parser.add_argument('cases', type=Path)
    parser.add_argument('out', type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    models={'v12':policy(args.incumbent,args.incumbent_sha),'new':policy(args.candidate,args.candidate_sha)}
    paths={label:args.cases / label / 'snapshot.json' for label in (
        'armor-stash-v1.2-t7','v1.2-t1-crew-apple','v1.2-t3-whelp-crew-sprout')}
    armor,apple,whelp=map(read,paths.values())
    catalog={c['id']:c['cid'] for c in json.loads(tg.catalog_json())}
    names=[tg.action_name(i) for i in range(tg.N_ACTIONS)]
    assert armor['turn']==7 and armor['players'][0]['gold']==0 and armor['players'][0]['armor']==5
    assert apple['turn']==1 and apple['players'][5]['gold']==3
    assert whelp['turn']==3 and whelp['players'][0]['gold']==5
    armor10=copy.deepcopy(armor)
    armor10['players'][0]['armor']=10
    lasso=copy.deepcopy(whelp)
    lasso['players'][0]['shop'][4]['item']['Spell']['card']=catalog['BG28_512']
    refresh=copy.deepcopy(armor)
    refresh['players'][0]['hand']=[]
    refresh['players'][0]['free_refreshes']=1
    cases={
        't1_apple':probe(models,apple,5,names,('Buy(3)','Play { hand: 0, pos: 0 }','Buy(2)','Play { hand: 0, pos: 0 }')),
        't3_crew':probe(models,whelp,0,names,('Buy(3)','Play { hand: 0, pos: 0 }',('Buy(0)','Buy(1)','Buy(2)'))),
        't3_lasso':probe(models,lasso,0,names,('Buy(4)','Play { hand: 0, pos: 0 }')),
        't7_armor5':probe(models,armor,0,names),
        't7_armor10':probe(models,armor10,0,names),
        't7_refresh':probe(models,refresh,0,names),
    }
    publish(args.out,dict(iterations={k:v[1] for k,v in models.items()},
                          checkpoint_sha256=dict(v12=args.incumbent_sha,new=args.candidate_sha),
                          snapshot_sha256={label:sha(path) for label,path in paths.items()},
                          precision='cpu-bf16',engine=tg.build_info()['source_hash'],cases=cases))


if __name__=='__main__':
    main()
