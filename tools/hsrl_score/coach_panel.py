"""Paired development games with economy coaching and chain-level telemetry."""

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

from economic_coach import load
from score import compare, publish, read, sha, tenths


def play(runner, specs, model, bank, detector, *, fine_economy=False):
    seeds = [s['seed'] for s in specs]
    arena = runner.BcArena.with_warbands(seeds, True, 8, bank, 7, 1, 0, 'board-replay-t1')
    totals, marks = Counter(), {}
    # Route detection is based on the intended action and the witnessed hand/board after ending.
    names = [tg.action_name(i) for i in range(tg.N_ACTIONS)]
    end = names.index('EndTurn')
    main = ('apple_buy','crew_opening','crew_pair','coin','refresh','brann')
    ids = {c['cid']: c['id'] for c in json.loads(tg.catalog_json())}
    armor_stash = 1 + next(cid for cid, card in ids.items() if card == 'BG28_500')
    armor_seen, armor_cast = set(), set()
    t1, t3 = {}, {}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        while True:
            raw_slot, xf, xc, xl = arena.observe()
            slot = np.frombuffer(raw_slot, '<u4')
            n = len(slot)
            if not n:
                break
            arrays = (np.frombuffer(xf,'<f4').reshape(n,tg.OBS_FLOATS),
                      np.frombuffer(xc,'<i4').reshape(n,tg.OBS_CARDS),
                      np.frombuffer(xl,'u1').reshape(n,tg.N_ACTIONS))
            allowed = arrays[2]
            decisions = allowed.argmax(1)
            multi = allowed.sum(1)>1
            if multi.any():
                obs = tuple(torch.from_numpy(x[multi]).cuda() for x in arrays)
                scores = model(*obs).logits
                moves = scores.argmax(1)
                decisions[multi] = moves.cpu().numpy()
                context, gates = detector.masks(*obs)
                witness = gates.any(2).cpu().numpy()
                for j,label in enumerate(detector.HEADS):
                    if label not in main:
                        continue
                    tested = witness[:,j]
                    if not tested.any():
                        continue
                    acted = gates[:,j].gather(1,moves.unsqueeze(1)).squeeze(1).cpu().numpy()
                    totals[f'{label}_eligible'] += int(tested.sum())
                    totals[f'{label}_taken'] += int(acted.sum())
                    if fine_economy and label in ('coin', 'refresh', 'brann'):
                        condition = context[:,3] == 0 if label != 'brann' else context[:,9] == 0
                        focus = tested & condition.cpu().numpy()
                        totals[f'{label}_focus_eligible'] += int(focus.sum())
                        totals[f'{label}_focus_taken'] += int((focus & acted).sum())
                original_indices = np.flatnonzero(multi)
                if fine_economy:
                    hand = arrays[1][multi, detector.groups['hand'][1]]
                    cast_slots = np.asarray(detector.play)
                    turns = (20 * arrays[0][multi,0]).round().astype(int)
                    armor = (20 * arrays[0][multi,6]).round().astype(int)
                    eligible = (hand == armor_stash) & allowed[original_indices[:,None],cast_slots].astype(bool)
                    for k,j in zip(*np.nonzero(eligible), strict=True):
                        key = int(slot[original_indices[k]]), int(turns[k]), int(armor[k])
                        armor_seen.add(key)
                        if decisions[original_indices[k]] == cast_slots[j]:
                            armor_cast.add(key)
                for k in np.flatnonzero(witness[:,:4].any(1)):
                    original = original_indices[k]
                    turn = round(float(arrays[0][original,0])*20)
                    ix = slot[original]
                    episode = int(ix)
                    if turn == 1 and witness[k,:2].any() and episode not in marks:
                        marks[episode] = 'T1'
                    if turn == 3 and witness[k,3]:
                        marks[episode] = 'T3'
            assert allowed[np.arange(n),decisions].all()
            for j in np.flatnonzero(decisions == end):
                idx = int(slot[j]); turn = round(float(arrays[0][j,0])*20)
                if (turn == 1 and marks.get(idx) == 'T1') or (turn == 3 and marks.get(idx) == 'T3'):
                    p = json.loads(arena.state_json(idx))['players'][specs[idx]['seat']]
                    crew = [m for m in p['board'] if ids[m['card'] & 0xffff]=='PRE15_136260']
                    if turn == 1:
                        apple = any(ids.get(h['item'].get('Spell',{}).get('card'))=='BG28_966' for h in p['hand'])
                        t1[idx] = bool(crew and (apple or max(m['hp'] for m in crew) >= 4))
                    else:
                        whelps = sum(ids[m['card'] & 0xffff]=='PRE15_105523' for m in p['board'])
                        t3[idx] = bool(crew and whelps >= 2 and p['gold'] == 0)
            arena.step(decisions.tolist())
    rows = json.loads(arena.results())
    for s, r in zip(specs,rows,strict=True):
        assert all(r[k]==v for k,v in s.items())
    if fine_economy:
        for name, cases in (('eligible', armor_seen), ('taken', armor_cast)):
            totals[f'armor_above_five_{name}'] = sum(armor > 5 for _,_,armor in cases)
            totals[f'armor_below_five_{name}'] = sum(armor < 5 for _,_,armor in cases)
            totals[f'armor_exact_five_{name}'] = sum(armor == 5 for _,_,armor in cases)
    return rows, dict(steps=totals, opening=dict(n=len(t1),complete=sum(t1.values())),
                      pairing=dict(n=len(t3),complete=sum(t3.values())), ranks=Counter(r['rank'] for r in rows))


def main(args):
    sys.path.insert(0,str(args.v6.resolve()))
    import v4_evaluate as runner

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    proto = read(args.protocol)
    bank_receipt = read(args.v6/'banks/train.json')
    assert sha(bank_receipt['bank']) == bank_receipt['sha256']
    bank = WarbandBank(bank_receipt['bank'])
    base,_ = runner.load_model(str(args.checkpoint))
    candidate = load(args.checkpoint,args.armor,args.output/'economic-coach.pt')
    cert = read(args.output/'economic-coach.json')
    assert sha(args.output/'economic-coach.pt') == cert['sha256']
    raw = [[],[]]
    telemetry = [[],[]]
    for specs in read(args.manifest):
        for i, net in enumerate((base,candidate)):
            rows, stats = play(runner,specs,net,bank,candidate)
            for row in rows:
                row['score_tenths'] = tenths(proto,row['rank'])
            raw[i].extend(rows)
            telemetry[i].append(stats)
            print(i,stats,flush=True)
    report = dict(checkpoint=sha(args.checkpoint), coach=cert['sha256'], bank=bank_receipt['sha256'],
                  seeds_sha=sha(args.manifest), n=len(raw[0]), telemetry=telemetry,
                  score=compare(proto,*raw))
    publish(args.output/'economic-natural.json',report)
    with gzip.open(args.output/'economic-natural-rows.json.gz','wt',encoding='utf8') as stream:
        json.dump(dict(parent=raw[0],coach=raw[1]),stream,separators=(',',':'))
    print(report,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('v6','checkpoint','output','manifest','protocol'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--armor',type=Path)
    main(parser.parse_args())
