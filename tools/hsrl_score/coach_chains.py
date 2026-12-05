"""Witness complete held-out teaching lines and the archived live Brann decision."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import taverngym as tg
import torch

from coach_data import Curriculum, game, observation, pair_sources
from economic_coach import load
from score import publish


@torch.inference_mode()
def score(net, obs):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return net(*(torch.from_numpy(x[None]).cuda() for x in obs)).logits[0].float().cpu()


def play(net,state,seat,crew,whelp):
    g=game(state)
    moves=[]
    mask=g.legal_mask(seat)
    for _ in range(101):
        logits=score(net,observation(g,seat))
        action=int(logits.argmax())
        assert mask[action]
        name=tg.action_name(action)
        if not moves:
            slot=next(i for i,v in enumerate(state['players'][seat]['shop'])
                      if v['item'].get('Minion',{}).get('card')==crew)
            cid=next(i for i in range(tg.N_ACTIONS) if tg.action_name(i)==f'Buy({slot})')
            start_prob=float((logits/2).softmax(0)[cid])
        moves.append(name)
        if name=='EndTurn':
            state=json.loads(g.state_json())
            p=state['players'][seat]
            board=[m['card']&0xffff for m in p['board']]
            return dict(seed=state['seed'], moves=moves, start_p2=start_prob,
                        complete=crew in board and board.count(whelp)>=2 and p['gold']==0)
        g.step(seat,action)
        mask=g.legal_mask(seat)
    raise ValueError('Teaching chain exceeded the natural turn cap')


def main(args):
    torch.set_num_threads(4)
    model=load(args.checkpoint,args.armor,args.output/'economic-coach.pt')
    reference=model.parent.teacher
    curriculum=Curriculum(args.cases)
    anchor=curriculum.sources['v1.2-t3-whelp-crew-sprout']['players'][0]
    with gzip.open(args.source/'states-1.jsonl.gz','rt',encoding='utf8') as stream:
        cases=list(pair_sources(list(map(json.loads,stream)),anchor,np.random.default_rng(60153)))
    cases.append((curriculum.sources['v1.2-t3-whelp-crew-sprout'],0))
    assert len(cases)>4
    result={}
    for label,p in (('parent',reference),('candidate',model)):
        r=[play(p,s,i,curriculum.ids['crew'],curriculum.ids['whelp']) for s,i in cases]
        result[label]=dict(n=len(r),complete=sum(c['complete'] for c in r),
                           median_start_p2=float(np.median([c['start_p2'] for c in r])),rows=r)
    data=np.load(args.brann)
    for label,p in (('parent',reference),('candidate',model)):
        logits=score(p,tuple(data[k] for k in ('x','c','m')))
        result[label]['live_brann_p2']=float((logits/2).softmax(0)[int(data['action'])])
    publish(args.output/'economic-chains.json',result)
    print({k:{a:v for a,v in r.items() if a!='rows'} for k,r in result.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('checkpoint','armor','source','cases','output','brann'):
        parser.add_argument(arg,type=Path)
    main(parser.parse_args())
