"""Use development evidence to choose the next scheduled autonomous segment."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

from score import compare, publish, read, sha, tenths


def endpoint_for(stage):
    import torch

    endpoint=stage/'endpoint.sha256'
    if endpoint.is_file():
        digest,file=endpoint.read_text().split(maxsplit=1)
        checkpoint=Path(file.strip())
        assert sha(checkpoint)==digest
        return checkpoint,digest
    checkpoint=stage/'training/latest.pt'
    if not checkpoint.is_file():
        return None,None
    experiment=read(stage/'experiment.json')
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    first=experiment['parent_iteration']
    last=state['iteration']
    if last<=first:
        return None,None
    assert state['meta']['first_seed']==experiment['first_seed']
    width=state['meta']['games']
    assert state['next_game_seed']==experiment['first_seed']+last*width
    assert len(state['rollout_history'])==last and len(state['optimizer']['state'])==127
    for iteration in range(first+1,last+1):
        file=stage/'training'/f'iteration-{iteration:03}.json'
        if not file.is_file():
            return None,None
        row=read(file)
        assert row['iteration']==iteration and row['sampling']['terminal_events']==width
        assert row['optimization']['optimizer_steps']>0
    digest=sha(checkpoint)
    publish(stage/'salvaged-endpoint.json',dict(checkpoint=str(checkpoint),sha256=digest,
                                                  iteration=last,next_seed=state['next_game_seed']))
    return checkpoint,digest


def development(args):
    import torch
    import taverngym as tg
    from taverngym._core import WarbandBank

    a=args.root
    stage=a/'phase-a'
    output_path = args.output or a/'phase-a-development.json'
    snapshot = read(args.snapshot_receipt) if args.snapshot_receipt else None
    if snapshot:
        checkpoint = Path(snapshot['checkpoint']).resolve()
        digest = snapshot['sha256']
        if not args.output or not checkpoint.is_relative_to(stage/'training') or not snapshot['finite'] or sha(checkpoint) != digest:
            raise ValueError('An interim comparison must use an audited local snapshot and a separate output')
    else:
        checkpoint,digest=endpoint_for(stage)
    if checkpoint is None:
        publish(output_path,dict(valid=False,reason='missing training endpoint'))
        return
    v6=a.parent/'37.2-firestone-v6-20261203'
    sys.path.insert(0,str(v6))
    import v4_evaluate as runner

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    assert tg.build_info()['source_hash']=='0963576e72ab7c8a'
    specs=read(args.panel/'dev-seeds.json')
    protocol=read(stage/'37.2-hsrl-score.json')
    bank=read(v6/'banks/train.json')
    assert sha(bank['bank'])==bank['sha256']
    model,(iteration,_)=runner.load_model(str(checkpoint))
    if snapshot:
        assert iteration == snapshot['iteration']
    library=WarbandBank(bank['bank'])
    parent=[]
    candidate=[]
    for i,chunk in enumerate(specs):
        with gzip.open(args.panel/f'v6-{i}.json.gz','rt',encoding='utf8') as stream:
            incumbent=json.load(stream)
        assert incumbent['bank_sha256']==bank['sha256']
        new_rows=runner.play(chunk,model,library,'board-replay-t1')
        for out in (incumbent['rows'],new_rows):
            for r,s in zip(out,chunk,strict=True):
                assert all(r[k]==v for k,v in s.items())
                r['score_tenths']=tenths(protocol,r['rank'])
        parent+=incumbent['rows']
        candidate+=new_rows
    output=dict(valid=True,checkpoint=str(checkpoint),sha256=digest,iteration=iteration,n=len(candidate),
                parent_rank=Counter(r['rank'] for r in parent), candidate_rank=Counter(r['rank'] for r in candidate),
                paired=compare(protocol,parent,candidate))
    for is_mech in (False,True):
        filt=lambda rows:[r for r in rows if bool(r['lobby']&16)==is_mech]
        output['mech' if is_mech else 'no_mech']=compare(protocol,filt(parent),filt(candidate))
    publish(output_path,output)
    print(output,flush=True)


def next_run(args):
    import torch

    root=args.root
    audits=root.parent
    source=root/'phase-a'
    target=root/'phase-b'
    prior=audits/'37.2-hsrl-t20-focal-3h-20261203'
    dev_file=root/'phase-a-development.json'
    dev=read(dev_file) if dev_file.exists() else dict(valid=False,reason='development job did not complete')
    continuation=dev['valid'] and dev['paired']['delta'] >= -.025 and dev['paired']['delta_ci95'][1] >= -.005
    preferred=source if continuation else prior
    if continuation:
        checkpoint,digest=Path(dev['checkpoint']),dev['sha256']
    else:
        checkpoint,digest=endpoint_for(prior)
    assert sha(checkpoint)==digest
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if continuation:
        assert state['iteration']==dev['iteration'] and digest==dev['sha256']
    pressure=root/'donors/late'
    late=read(pressure/'validation.json')
    coverage=late['pressure']['rounds']['12']['reached']
    difficulty=late['score_difference']['delta']
    use_late=coverage>=378 and -.19<=difficulty<=-.045
    bank=pressure if use_late else audits/'37.2-high-pressure-20261204'
    asset=read(bank/'banks/train.json')
    config=dict(parent=str(checkpoint), parent_sha256=digest, parent_iteration=state['iteration'],
                parent_next_seed=state['next_game_seed'],first_seed=3722587466000000000,
                pressure_every=4 if use_late else 8,pressure_sha256=asset['sha256'],
                pressure_arena=str(bank/'banks/train-arena.json'))
    teach=root/'teaching'
    coached=read(teach/'economic-natural.json')
    chains=read(teach/'chains/economic-chains.json')
    integrity=target/'preflight/receipt.json'
    preflight=read(integrity) if integrity.is_file() else None
    allow_coach=(preflight is not None and preflight['engine']=='2f7f524d7b955564' and
                 preflight['updates']==0 and preflight['same_guidance']['log_ratio_rms'] < .003 and
                 coached['score']['delta_ci95'][0] >= -.03 and chains['candidate']['complete'] > chains['parent']['complete'])
    if allow_coach:
        armor=audits/'37.2-armor-teaching-20261204/residual/armor-residual.pt'
        teacher=prior/'training/latest.pt'
        policy=teach/'economic-coach.pt'
        config['coach']=dict(initial_weight=.65,rounds=144,artifact=str(policy),artifact_sha256=sha(policy),
                             armor=str(armor),armor_sha256=sha(armor),reference=str(teacher),reference_sha256=sha(teacher))
    publish(target/'experiment.json',config)
    publish(target/'selection.json',dict(parent_source=preferred.name,parent_sha256=digest,chosen_late=use_late,
                                        late_dev_delta=difficulty,late_t12_reached=coverage,
                                        coaching=allow_coach,phase_a_development=dev))
    inputs=[*sorted(target.glob('*.py')),*sorted(target.glob('*.sh')),*sorted(target.glob('*.json')),
            target/'source-commit.txt',target/'training/preflight.json',bank/'banks/train-arena.json']
    (target/'inputs.sha256').write_text(''.join(f'{sha(path)}  {path}\n' for path in inputs),encoding='utf8')
    print(read(target/'selection.json'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('development','prepare-next'))
    parser.add_argument('root',type=lambda p:Path(p).resolve())
    parser.add_argument('--panel',type=Path)
    parser.add_argument('--snapshot-receipt',type=Path)
    parser.add_argument('--output',type=Path)
    a=parser.parse_args()
    if a.mode=='development':
        development(a)
    else:
        next_run(a)
