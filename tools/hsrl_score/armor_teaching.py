"""Fit and validate one isolated, actor-only armor lesson on the 2424 champion."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import json
from pathlib import Path

import numpy as np
import taverngym as tg
import torch
from torch.nn import functional as F
from taverngym.ppo_train import MODEL, EntityPolicy

from armor_capture import CHAMPION_SHA
from score import publish, sha


def observation(game, seat):
    floats, cards = game.observe(seat)
    return tuple(np.frombuffer(data, dtype).copy() for data, dtype in
                 ((floats, '<f4'), (cards, '<i4'), (game.legal_mask(seat), 'u1')))


def examples(folder, split, anchor):
    catalog = {c['id']: c['cid'] for c in json.loads(tg.catalog_json())}
    armor_card, hooktail = catalog['BG28_500'], catalog['BG27_005']
    names = [tg.action_name(i) for i in range(tg.N_ACTIONS)]
    card_text = {c['cid']: c['text'].lower() for c in json.loads(tg.catalog_json())}
    template = next(s['item']['Minion'] for s in anchor['players'][0]['shop']
                    if s['item'].get('Minion', {}).get('card') == hooktail)
    end = names.index('EndTurn')
    output = []

    def add(obs, state, seat, play, kind, direction=0, target=-1):
        player = state['players'][seat]
        output.append(dict(obs=obs, action=play, kind=kind, direction=direction, target=target,
                           seed=state['seed'], turn=state['turn'], hero=player['hero'],
                           gold=player['gold'], armor=player['armor']))

    def variants(state, anchor_only=False):
        seat = state['seed'] % 8
        if anchor_only:
            # The original case is seat 0 in the recorded fixture, regardless of seed modulo.
            seat = 0
        player = state['players'][seat]
        if len(player['hand']) >= 9 or player['pending'] or state['phase'] != 'Recruit':
            return
        if any(h['item'].get('Spell', {}).get('card') == armor_card for h in player['hand']) and not anchor_only:
            return
        seed = state['seed']
        edits = [(5 + seed % 9, False), (seed % 3, False), (3 + seed % 2, False)]
        if seed % 2 == 0:
            edits += [(5, True), (8, True)]
        if anchor_only:
            edits = [(10, False)]
        for amount, synergy in edits:
            current = deepcopy(state)
            p = current['players'][seat]
            p['armor'] = amount
            if anchor_only:
                slot = 0
            else:
                slot = len(p['hand'])
                p['hand'].append(dict(hid=current['next_eid'], item={'Spell': {'card': armor_card, 'data': 0}},
                                      locked=0, link=0, group=0, group_left=0, temporary=False,
                                      src=0, combined=False, held=False, held_gold=0))
                current['next_eid'] += 1
            if synergy and len(p['board']) >= 2:
                minion = dict(template, eid=current['next_eid'], pool_copies=0)
                current['next_eid'] += 1
                if len(p['board']) == 7:
                    p['board'][-1] = minion
                else:
                    p['board'].append(minion)
            g = tg.Game.from_json(json.dumps(current))
            o = observation(g, seat)
            play = names.index(f'Play {{ hand: {slot}, pos: 0 }}')
            if not o[2][play] or not o[2][end]:
                continue
            g.step(seat, play)
            result = json.loads(g.state_json())['players'][seat]
            if result['armor'] != 5 or len(result['hand']) >= len(p['hand']):
                continue
            payoff = any(result.get(k) != p.get(k) for k in
                         ('health', 'gold', 'gold_next_turn', 'board', 'shop', 'pending', 'effects', 'quests',
                          'rewards', 'counters', 'powers', 'trinkets', 'free_refreshes', 'owed', 'hand_queue'))
            if payoff:
                # Known engine payoff is protected, including positive and ambiguous armor tradeoffs.
                add(o, current, seat, play, 'synergy_equal' if amount == 5 else 'synergy_other')
            elif amount >= 5:
                add(o, current, seat, play, 'anchor' if anchor_only else 'hold_equal' if amount == 5 else 'hold_high',
                    -1, end if anchor_only else -1)
            elif amount <= 2:
                use_now = p['gold'] <= 1 and (amount == 0 or p['health'] <= 23)
                add(o, current, seat, play, 'use_low', int(use_now))
            else:
                add(o, current, seat, play, 'use_marginal')

        if anchor_only or not 2 <= player['gold'] <= 4 or seed % 2:
            return
        slots = [i for i,s in enumerate(player['shop']) if s['item'].get('Spell') and not s['frozen']]
        if not slots:
            return
        slot = slots[-1]
        # Buying is a weaker label. Spare buying power or real spell payoffs can justify saving it.
        for amount in (7 + seed % 6, seed % 3):
            current = deepcopy(state)
            p = current['players'][seat]
            p['armor'] = amount
            p['shop'][slot]['item'] = {'Spell': {'card': armor_card, 'data': 0}}
            p['shop'][slot]['price'] = None
            g = tg.Game.from_json(json.dumps(current))
            o = observation(g, seat)
            buy = names.index(f'Buy({slot})')
            if not o[2][buy] or not any(o[2][names.index(f'Buy({i})')] for i in range(slot)):
                continue
            g.step(seat, buy)
            after = json.loads(g.state_json())['players'][seat]
            if after['gold'] != p['gold'] - 3 or after['armor'] != amount:
                continue
            # Retain low-armor purchasing and high-armor buying with spell-related engines.
            ids = [m['card'] for m in p['board']] + [p['hero']]
            if any(any(term in card_text.get(cid & 0xffff, '') for term in ('tavern spell', 'cast a spell', 'play a spell'))
                   for cid in ids if cid is not None) or p['deity'] or p['quests']:
                continue
            add(o, current, seat, buy, 'buy_high' if amount >= 5 else 'buy_low', -1 if amount >= 5 else 0)

    with gzip.open(folder / f'states-{split}.jsonl.gz', 'rt', encoding='utf8') as stream:
        for line in stream:
            variants(json.loads(line))
    if split == 0:
        variants(anchor, anchor_only=True)
    return output


def stack(rows):
    return tuple(torch.from_numpy(np.stack(group)).cuda() for group in zip(*(r['obs'] for r in rows), strict=True))


def logits(model, obs):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return model(*obs)


def witness(rows, model):
    with torch.inference_mode():
        out = [logits(model, stack(rows[i:i+128])).logits.float().cpu()
               for i in range(0, len(rows), 128)]
    return torch.cat(out)


def metrics(rows, scores):
    results = defaultdict(list)
    p2 = (scores / 2).softmax(dim=1)
    for i, row in enumerate(rows):
        action = row['action']
        results[row['kind']].append((float(p2[i, action]), int(scores[i].argmax()) == action))
    return {kind: dict(n=len(values), p2_mean=float(np.mean([v[0] for v in values])),
                       p2_median=float(np.median([v[0] for v in values])),
                       p2_below_1pct=sum(v[0] < .01 for v in values), greedy=sum(v[1] for v in values))
            for kind, values in results.items()}


def distill(old, new, allowed):
    old_p = (old.float() / 2).softmax(-1)
    old_l = (old.float() / 2).log_softmax(-1).masked_fill(~allowed, 0)
    new_l = (new.float() / 2).log_softmax(-1).masked_fill(~allowed, 0)
    return (old_p * (old_l - new_l)).sum(-1)


def margins(scores, legal, action):
    index = torch.arange(len(scores), device=scores.device)
    other = legal.clone()
    other[index, action] = False
    return scores[index, action].float() / 2 - torch.logsumexp(scores.float().masked_fill(~other, -torch.inf)/2, 1)


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(2424)
    assert sha(args.checkpoint) == CHAMPION_SHA
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    assert state['iteration'] == 2424 and tg.build_info()['source_hash'] == '0963576e72ab7c8a'
    anchor = json.loads(args.anchor.read_bytes())
    train, valid = [examples(args.output, split, anchor) for split in (0, 1)]
    assert {r['seed'] for r in train}.isdisjoint(r['seed'] for r in valid)
    assert {r['kind'] for r in valid} >= {'hold_equal', 'hold_high', 'use_low', 'synergy_equal'}
    print('contexts', *[Counter(r['kind'] for r in rows) for rows in (train, valid)], flush=True)
    model = EntityPolicy(**MODEL).cuda().eval()
    model.load_state_dict(state['model'], strict=True)
    teacher = EntityPolicy(**MODEL).cuda().eval()
    teacher.load_state_dict(state['model'], strict=True)
    teacher.requires_grad_(False)
    base_eval = witness(valid, teacher)
    anchor_row = next(r for r in train if r['kind'] == 'anchor')
    anchor_before = witness([anchor_row], teacher)

    data = np.load(args.output / 'replay-0.npz')
    replay = tuple(torch.from_numpy(data[k]).cuda() for k in ('x', 'c', 'm'))
    valid_data = np.load(args.output / 'replay-1.npz')
    independent = tuple(torch.from_numpy(valid_data[k]).cuda() for k in ('x', 'c', 'm'))
    inputs = stack(train)
    action = torch.tensor([r['action'] for r in train], device='cuda')
    direction = torch.tensor([r['direction'] for r in train], device='cuda')
    index = {kind: np.array([i for i,r in enumerate(train) if r['kind'] == kind])
             for kind in set(r['kind'] for r in train)}
    model.value.requires_grad_(False)
    model.placement.requires_grad_(False)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=8e-5, weight_decay=0)
    # Armor is global feature 6 in this frozen observation contract. Increase the
    # update scale for that input column so the network can separate the paired
    # low-/high-armor examples without leaning on shared card or slot preferences.
    assert np.isclose(anchor_row['obs'][0][6], .5)
    projection_scale = torch.ones_like(model.global_projection.weight)
    projection_scale[:, 6] = 12
    model.global_projection.weight.register_hook(lambda grad: grad * projection_scale)
    high = {(r['seed'], r['turn']): i for i,r in enumerate(train) if r['kind'] in ('hold_high', 'hold_equal')}
    pairs = np.array([(high[(r['seed'], r['turn'])], i) for i,r in enumerate(train)
                      if r['kind'] == 'use_low' and (r['seed'], r['turn']) in high])
    assert len(pairs) > 100
    updates = 120
    rng = np.random.default_rng(2424)
    for step in range(updates):
        pick = np.concatenate([rng.choice(ix, min(len(ix), 18 if kind.startswith(('hold', 'use')) else 10), replace=False)
                               for kind, ix in sorted(index.items())])
        paired = pairs[rng.choice(len(pairs), 24, replace=False)]
        pair_start = len(pick)
        pick = np.concatenate((pick, paired.flatten()))
        rows = torch.from_numpy(pick).cuda()
        old_ix = torch.from_numpy(rng.choice(len(replay[0]), 112, replace=False)).cuda()
        replay_obs = tuple(x[old_ix] for x in replay)
        lesson = tuple(x[rows] for x in inputs)
        obs = tuple(torch.cat((x, y)) for x,y in zip(lesson, replay_obs, strict=True))
        with torch.no_grad():
            base = logits(teacher, obs)
        new = logits(model, obs)
        count = len(rows)
        mask = obs[2].bool()
        score = new.logits[:count].float()
        margin = margins(score, mask[:count], action[rows])
        sign = direction[rows]
        target = torch.where(sign < 0, 4.8, -0.25)
        # Lower the odds on already capped armor, and maintain a reasonable chance of a free gain.
        active = sign != 0
        errors = F.smooth_l1_loss(torch.minimum(sign[active] * margin[active], target[active]),
                                  target[active], reduction='none')
        weights = torch.tensor([.33 if train[i]['kind'] == 'buy_high' else 1. for i in pick], device='cuda')
        lesson_loss = (errors * weights[active]).mean()
        # Explicitly support ending on the reviewed full-board state.
        anchor_i = int(np.flatnonzero(pick == index['anchor'][0])[0])
        anchor_end = anchor_row['target']
        end_loss = (-F.log_softmax(score[anchor_i] / 2, dim=0)[anchor_end]).clamp_min(0)
        replay_loss = distill(base.logits[count:], new.logits[count:], mask[count:]).mean()
        avoid = sign < 0
        protect = distill(base.logits[:count][~avoid], new.logits[:count][~avoid], mask[:count][~avoid]).mean()
        pair_margins = margin[pair_start:].view(-1, 2)
        order_loss = F.softplus(pair_margins[:, 0] - pair_margins[:, 1] + 3.).mean()
        base_margin = margins(base.logits[:count], mask[:count], action[rows])
        positive_guard = F.relu(base_margin[~avoid].clamp(max=6) - margin[~avoid] - .75).mean()
        value = F.mse_loss(new.value.float(), base.value.float())
        loss = lesson_loss + .3 * end_loss + .8 * order_loss + 12 * replay_loss + 5 * protect + 2 * positive_guard + 2 * value
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite lesson; no candidate written')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 20 == 19:
            print(step+1, *(round(x.detach().item(), 4) for x in (lesson_loss, replay_loss, protect, order_loss)), flush=True)

    current = witness(valid, model)
    anchor_after = witness([anchor_row], model)
    replay_kl, agreements, value_drifts = [], [], []
    with torch.inference_mode():
        for batch in zip(*(x.split(128) for x in independent), strict=True):
            old, new = logits(teacher, batch), logits(model, batch)
            replay_kl.extend(distill(old.logits, new.logits, batch[2].bool()).tolist())
            agreements.extend((new.logits.argmax(1) == old.logits.argmax(1)).tolist())
            value_drifts.extend((new.value.float() - old.value.float()).abs().tolist())
    before, after = metrics(valid, base_eval), metrics(valid, current)
    receipt = dict(checkpoint_sha256=CHAMPION_SHA, iteration=2424, updates=updates, train=len(train), valid=len(valid),
                   distinct_valid_heroes=len({r['hero'] for r in valid}),
                   valid_gold=Counter(r['gold'] for r in valid),
                   valid_armor=Counter(r['armor'] for r in valid),
                   before=before, after=after,
                   anchor=dict(before=(anchor_before / 2).softmax(1)[0, anchor_row['action']].item(),
                               after=(anchor_after / 2).softmax(1)[0, anchor_row['action']].item(),
                               end_after=(anchor_after / 2).softmax(1)[0, anchor_row['target']].item(),
                               best_after=tg.action_name(int(anchor_after.argmax()))),
                   ordinary=dict(n=len(replay_kl), kl=float(np.mean(replay_kl)),
                                 greedy_agreement=float(np.mean(agreements)),
                                 value_mae=float(np.mean(value_drifts))))
    # Write only a supervised policy artifact. Historical PPO optimizer/RNG stays in the champion.
    candidate = args.output / 'armor-candidate.pt'
    torch.save(dict(model={k: v.cpu() for k,v in model.state_dict().items()}, iteration=2424,
                    meta=dict(state['meta'], supervised_parent=CHAMPION_SHA, supervised_scope='armor-resources')),
               candidate.with_suffix('.partial'))
    candidate.with_suffix('.partial').replace(candidate)
    receipt['candidate_sha256'] = sha(candidate)
    publish(args.output / 'armor-results.json', receipt)
    print(receipt, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'anchor', 'output'):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
