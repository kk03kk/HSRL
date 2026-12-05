"""Fit reversible, scoped exploration guidance while retaining the champion trunk."""

import argparse
import json
from pathlib import Path

import numpy as np
import taverngym as tg
import torch
from torch import nn
from torch.nn import functional as F
from taverngym.entity_policy import PolicyOutput

from armor_adapter import make as load_armor
from armor_teaching import distill
from coach_data import IDS
from score import publish, sha


class Coach(nn.Module):
    HEADS = ('apple_buy', 'crew_opening', 'apple_play', 'crew_pair', 'whelp_pair', 'coin', 'refresh', 'brann')

    def __init__(self, parent):
        super().__init__()
        self.parent = parent.requires_grad_(False)
        self.groups = parent.groups
        self.net = nn.Sequential(nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, len(self.HEADS)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        catalog = json.loads(tg.catalog_json())
        self.ids = {k:1+next(c['cid'] for c in catalog if c['id'] == v) for k,v in IDS.items()}
        battlecry = torch.zeros(tg.N_CARDS, dtype=torch.bool)
        synergy = torch.zeros(tg.N_CARDS, dtype=torch.bool)
        for card in catalog:
            text = card['text'].lower()
            battlecry[card['cid'] + 1] = 'battlecry:' in text and card['kind'] == 'minion'
            synergy[card['cid'] + 1] = any(w in text for w in (
                'after you refresh', 'whenever you refresh', 'when you refresh',
                'each time you refresh', 'you cast a tavern spell', 'you cast a spell'))
        self.register_buffer('battlecry', battlecry, persistent=False)
        self.register_buffer('synergy', synergy, persistent=False)
        names = [tg.action_name(i) for i in range(tg.N_ACTIONS)]
        self.play = [names.index(f'Play {{ hand: {i}, pos: 0 }}') for i in range(self.groups['hand'][2])]
        self.buy = [names.index(f'Buy({i})') for i in range(self.groups['shop'][2])]
        self.refresh = [names.index('Refresh')]

    def masks(self, x, cards, legal):
        board, hand, shop = (cards[:, self.groups[k][1]].long() for k in ('board','hand','shop'))
        turn = (x[:,0] * 20).round().int()
        gold = (x[:,7] * 10).round().int()
        t1,t3 = turn == 1, turn == 3
        board_n, hand_n = (board > 0).sum(1), (hand > 0).sum(1)
        bcry = self.battlecry[hand].sum(1)
        sy = self.synergy[board].sum(1) + self.synergy[cards[:,:3].long()].sum(1)
        apples = shop == self.ids['apple']
        crews = shop == self.ids['crew']
        whelps = shop == self.ids['whelp']
        owns_crew = (board == self.ids['crew']).any(1) | (hand == self.ids['crew']).any(1)
        own_whelp = (board == self.ids['whelp']).sum(1) + (hand == self.ids['whelp']).sum(1)
        early = (turn >= 3) & (turn <= 4) & (gold <= 2) & (board_n <= 3) & (sy == 0)
        boot = t1 & (gold == 3) & apples.any(1) & crews.any(1) & (board_n == 0) & (hand_n == 0)
        after_apple = t1 & (gold == 2) & crews.any(1) & ~apples.any(1) & (board_n == 0) & (hand_n == 0)
        group_masks = (
            (self.buy, apples & (boot | (t1 & (gold == 1) & owns_crew))[:,None]),
            (self.buy, crews & (boot | after_apple)[:,None]),
            (self.play, (hand == self.ids['apple']) & t1[:,None] & (crews.any(1) | owns_crew)[:,None]),
            (self.buy, crews & (t3 & (gold >= 2) & (((gold == 5) & (own_whelp == 1) & (whelps.sum(1) >= 2)) |
                         ((gold == 2) & (own_whelp >= 2))))[:,None]),
            (self.buy, whelps & (t3 & (gold == 3) & (own_whelp > 0) & owns_crew)[:,None]),
            (self.play, (hand == self.ids['coin']) & early[:,None] & (hand_n == 1)[:,None]),
            (self.refresh, (early & (hand_n == 0) & (x[:,14] > 0))[:,None]),
            (self.play, (hand == self.ids['brann'])),
        )
        group = torch.zeros((len(x), len(self.HEADS), tg.N_ACTIONS), device=x.device, dtype=torch.bool)
        for n,(slots, valid) in enumerate(group_masks):
            group[:,n,slots] = valid & legal[:,slots].bool()
        vector = torch.stack((x[:,0], x[:,5], x[:,6], x[:,7], x[:,11], x[:,12], x[:,14], board_n / 7,
                              hand_n / 10, bcry / 4, sy / 4, owns_crew.float(), own_whelp / 3,
                              whelps.sum(1) / 3), dim=1)
        return vector, group

    def revise(self, logits, vector, groups):
        adjustments = 62 * self.net(vector).tanh()
        return logits.float() + (adjustments.unsqueeze(-1) * groups).sum(1)

    def forward(self, x, c, legal):
        base = self.parent(x,c,legal)
        vector, groups = self.masks(x,c,legal)
        return PolicyOutput(self.revise(base.logits, vector, groups), base.value, base.placement_logits)


def load(checkpoint, armor, artifact=None):
    parent = load_armor(checkpoint, armor)
    if armor is None:
        parent = parent.teacher
    model = Coach(parent).cuda().eval()
    if artifact:
        state = torch.load(artifact, map_location='cpu', weights_only=True)
        assert state['parent'] == sha(checkpoint) and state['armor'] == (sha(armor) if armor else None)
        model.net.load_state_dict(state['coach'], strict=True)
    return model


def load_guidance(config):
    for key in ('artifact', 'armor', 'reference'):
        if sha(config[key]) != config[key + '_sha256']:
            raise ValueError(f'Guidance {key} checksum mismatch')
    return load(Path(config['reference']), Path(config['armor']), Path(config['artifact']))


def apply_guidance(coach, output, features, cards, legal, weight, pair_weight=1.0):
    if not weight:
        return output
    # PPO and inference wrap the backbone in BF16 at different call sites.
    # Keep the amplified residual identical in either entry point.
    with torch.no_grad(), torch.autocast(device_type=features.device.type, enabled=False):
        x, targets = coach.parent.context(features, cards)
        offset = coach.parent.correct(torch.zeros_like(output.logits, dtype=torch.float32), x, targets)
        lesson, available = coach.masks(features, cards, legal)
        if pair_weight != 1.0:
            changes = 62 * coach.net(lesson).tanh()
            changes[:, 3:5] *= pair_weight
            offset = offset + (changes.unsqueeze(-1) * available).sum(1)
        else:
            offset = coach.revise(offset, lesson, available)
    return output._replace(logits=output.logits.float() + weight * offset)


class AnchoredPolicy(nn.Module):
    def __init__(self, base, guidance, config):
        super().__init__()
        self.base = base
        self.guidance = guidance
        self.weight = float(config['floor_weight'])
        self.pair_weight = float(config.get('pair_weight', 1.0))

    def forward(self, features, cards, legal):
        return apply_guidance(self.guidance, self.base(features, cards, legal),
                              features, cards, legal, self.weight, self.pair_weight)


def sample_raw(model, tensors):
    chunks = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for items in zip(*(x.split(128) for x in tensors), strict=True):
            chunks.append(model.parent(*items).logits.float())
    return torch.cat(chunks).clone()


def dataset(model, path):
    data = np.load(path)
    obs = tuple(torch.from_numpy(data[k]).cuda() for k in ('x','c','m'))
    vector, groups = model.masks(*obs)
    targets = torch.from_numpy(data['action']).long().cuda()
    r = torch.arange(len(targets), device='cuda')
    selected_head = groups[r,:,targets]
    nonempty = selected_head.any(1)
    acceptable = (groups & selected_head.unsqueeze(-1)).any(1)
    result = dict(obs=obs, vector=vector, groups=groups, base=sample_raw(model, obs), acceptable=acceptable,
                  supported=nonempty, goal=torch.from_numpy(data['goal']).cuda(), lessons=data['lesson'],
                  seeds=data['seed'])
    return result


def margin(logits, group):
    return torch.logsumexp((logits / 2).masked_fill(~group, -torch.inf), 1) - torch.logsumexp(
        (logits / 2).masked_fill(group, -torch.inf), 1)


def metrics(data, logits):
    result = {}
    p = ((logits.float() / 2).softmax(1) * data['acceptable']).sum(1)
    for label in np.unique(data['lessons']):
        kinds = {}
        for name, direction in [('raised', data['goal'] > 0), ('reduced', data['goal'] < 0), ('protected', data['goal'] == 0)]:
            select = (torch.from_numpy(data['lessons']==label).cuda() & direction & data['supported'])
            ys = p[select]
            if len(ys):
                kinds[name] = dict(n=len(ys), mean=ys.mean().item(), median=ys.median().item())
        result[label] = kinds
    return result


def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(20261204)
    model = load(args.checkpoint, args.armor)
    train, valid = [dataset(model,args.output / f'cases-{i}.npz') for i in (0,1)]
    assert set(train['seeds']).isdisjoint(valid['seeds'])
    replay = np.load(args.dataset/'replay-0.npz')
    x = tuple(torch.from_numpy(replay[k]).cuda() for k in ('x','c','m'))
    rv,rg = model.masks(*x)
    base_replay = sample_raw(model,x)
    active = train['supported'] & (train['goal'] != 0)
    neutral = train['supported'] & (train['goal'] == 0)
    mask = train['obs'][2].bool()
    floor = (train['goal'][active].abs() / (1-train['goal'][active].abs())).log()
    increased = train['goal'][active] > 0
    learning_goals = torch.where(increased,floor,-floor)
    opt = torch.optim.AdamW(model.net.parameters(), lr=.012, weight_decay=0)
    for step in range(160):
        logits = model.revise(train['base'], train['vector'], train['groups'])
        chosen = margin(logits[active], train['acceptable'][active])
        misses = torch.where(increased, F.relu(learning_goals-chosen), F.relu(chosen+learning_goals))
        protect = distill(train['base'][neutral], logits[neutral], mask[neutral]).mean()
        guard = distill(base_replay, model.revise(base_replay,rv,rg), x[2].bool()).mean()
        unclipped = model.net(train['vector']).square().mean()
        loss = misses.mean() + .6 * protect + 2 * guard + .03 * unclipped
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite coach update')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.inference_mode():
        scores = model.revise(valid['base'], valid['vector'], valid['groups'])
        untouched = ~valid['groups'].any(1)
        assert torch.equal(scores[untouched], valid['base'][untouched])
    result = dict(parent=sha(args.checkpoint), armor=sha(args.armor) if args.armor else None,
                  supported=[int(p['supported'].sum()) for p in (train,valid)],
                  before=metrics(valid,valid['base']), after=metrics(valid,scores), updates=160)
    target = args.output/'economic-coach.pt'
    torch.save(dict(parent=result['parent'], armor=result['armor'],
                   coach={k:v.cpu() for k,v in model.net.state_dict().items()}), target)
    result['sha256'] = sha(target)
    publish(args.output/'economic-coach.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('checkpoint','dataset','output'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--armor',type=Path)
    main(parser.parse_args())
