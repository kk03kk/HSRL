"""Learn an isolated actor residual for Armor Stash, preserving the base policy."""

import argparse
import json
from pathlib import Path

import numpy as np
import taverngym as tg
import torch
from torch import nn
from torch.nn import functional as F
from taverngym.entity_policy import PolicyOutput
from taverngym.ppo_train import FixedBatchPolicy

from armor_capture import CHAMPION_SHA
from armor_teaching import distill, examples, margins, metrics, stack
from score import publish, sha


class ArmorAdapter(nn.Module):
    """A learned logit correction for buying/casting the observed armor spell."""

    def __init__(self, teacher):
        super().__init__()
        self.teacher = teacher.requires_grad_(False)
        self.groups = teacher.groups
        self.net = nn.Sequential(nn.Linear(9, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        cards = json.loads(tg.catalog_json())
        self.armor_card = 1 + next(x['cid'] for x in cards if x['id'] == 'BG28_500')
        spell_trigger = torch.zeros(tg.N_CARDS, dtype=torch.bool)
        for card in cards:
            text = card['text'].lower()
            spell_trigger[card['cid'] + 1] = any(s in text for s in (
                'you cast a tavern spell', 'you cast a spell', 'you play a spell', 'you have cast a spell',
                'you cast spells', "you've cast this turn", 'each spell you cast'))
        self.register_buffer('spell_trigger', spell_trigger, persistent=False)
        names = [tg.action_name(i) for i in range(tg.N_ACTIONS)]
        self.play = [names.index(f'Play {{ hand: {i}, pos: 0 }}') for i in range(self.groups['hand'][2])]
        self.buy = [names.index(f'Buy({i})') for i in range(self.groups['shop'][2])]

    def context(self, features, cards):
        board = cards[:, self.groups['board'][1]]
        hand = cards[:, self.groups['hand'][1]]
        shop = cards[:, self.groups['shop'][1]]
        global_cards = cards[:, self.teacher.global_cards[0]]
        legal_targets = hand == self.armor_card, shop == self.armor_card
        vector = torch.stack((features[:, 6] * 2, features[:, 6].square() * 4,
                              features[:, 7], features[:, 5], features[:, 0],
                              self.spell_trigger[board.long()].sum(1),
                              self.spell_trigger[global_cards.long()].sum(1),
                              (hand > 0).sum(1) / 10, (board > 0).sum(1) / 7), 1)
        return vector, legal_targets

    def correct(self, base, context, targets):
        change = 70 * self.net(context).tanh()
        result = base.float().clone()
        for i, (slots, legal) in enumerate(zip((self.play, self.buy), targets, strict=True)):
            result[:, slots] += change[:, i:i+1] * legal
        return result

    def forward(self, features, cards, mask):
        base = self.teacher(features, cards, mask)
        x, targets = self.context(features, cards)
        return PolicyOutput(self.correct(base.logits, x, targets), base.value, base.placement_logits)


def make(checkpoint, artifact=None):
    assert sha(checkpoint) == CHAMPION_SHA
    parent = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert parent['iteration'] == 2424
    teacher = FixedBatchPolicy(256).cuda().eval()
    teacher.load_state_dict(parent['model'], strict=True)
    model = ArmorAdapter(teacher).cuda().eval()
    if artifact:
        adapter = torch.load(artifact, map_location='cpu', weights_only=True)
        assert adapter['parent'] == CHAMPION_SHA
        model.net.load_state_dict(adapter['residual'], strict=True)
    return model


def unpack(model, rows):
    obs = stack(rows)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        base = model.teacher(*obs).logits.float()
        context, targets = model.context(*obs[:2])
    return base.clone(), context.clone(), tuple(t.clone() for t in targets), obs[2].bool()


def train(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(2424)
    assert tg.build_info()['source_hash'] == '0963576e72ab7c8a'
    model = make(args.checkpoint)
    anchor = json.loads(args.anchor.read_bytes())
    train_rows, valid = [examples(args.dataset, s, anchor) for s in (0, 1)]
    assert {r['seed'] for r in train_rows}.isdisjoint(r['seed'] for r in valid)
    base, context, targets, legal = unpack(model, train_rows)
    action = torch.tensor([r['action'] for r in train_rows], device='cuda')
    direction = torch.tensor([r['direction'] for r in train_rows], device='cuda')
    anchors = [i for i,r in enumerate(train_rows) if r['kind'] == 'anchor']
    assert len(anchors) == 1
    target_plays, target_buys = (part.cpu().numpy() for part in targets)
    for i, row in enumerate(train_rows):
        action_id = row['action']
        assert ((action_id in model.play and target_plays[i, model.play.index(action_id)]) or
                (action_id in model.buy and target_buys[i, model.buy.index(action_id)]))
    positive = direction >= 0
    negative = ~positive
    original = margins(base, legal, action)
    opt = torch.optim.AdamW(model.net.parameters(), lr=.018, weight_decay=0)
    for _ in range(240):
        score = model.correct(base, context, targets)
        current = margins(score, legal, action)
        suppressed = F.relu(current[negative] + 4.8).mean()
        retained = F.relu(original[positive].clamp(max=8.) - current[positive] - .5).mean()
        preserve = distill(base[positive], score[positive], legal[positive]).mean()
        anchor_loss = F.relu(current[anchors] + 6.2).mean()
        loss = 1.5 * suppressed + 1.7 * retained + 3. * preserve + .08 * anchor_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    score = model.correct(base, context, targets).detach()
    after_base, after_context, after_targets, _ = unpack(model, valid)
    after = model.correct(after_base, after_context, after_targets).detach()
    a = anchors[0]
    receipt = dict(parent=CHAMPION_SHA, train=len(train_rows), valid=len(valid),
                   heroes=len({r['hero'] for r in valid}), reference=metrics(valid, after_base.cpu()),
                   candidate=metrics(valid, after.cpu()),
                   anchor=dict(cast=float((score[a]/2).softmax(0)[action[a]]),
                               end=float((score[a]/2).softmax(0)[train_rows[a]['target']]),
                               best=tg.action_name(int(score[a].argmax()))))
    # Contract check outside the correction's scope, including value and other heads.
    ordinary_data = np.load(args.dataset / 'replay-1.npz')
    ordinary = tuple(torch.from_numpy(ordinary_data[k]).cuda() for k in ('x','c','m'))
    untouched = 0
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for obs in zip(*(x.split(128) for x in ordinary), strict=True):
            old = model.teacher(*obs)
            new = model(*obs)
            affected = torch.zeros_like(obs[2], dtype=torch.bool)
            _, flags = model.context(*obs[:2])
            affected[:, model.play], affected[:, model.buy] = flags
            unaffected = ~affected
            assert torch.equal(new.logits[unaffected], old.logits.float()[unaffected])
            assert torch.equal(new.value, old.value) and torch.equal(new.placement_logits, old.placement_logits)
            untouched += int((~affected.any(1)).sum())
    receipt['ordinary'] = dict(states=len(ordinary[0]), bitwise_unchanged=untouched,
                               non_armor_logits_and_value_identical=True)
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / 'armor-residual.pt'
    if target.exists():
        raise FileExistsError(target)
    torch.save(dict(parent=CHAMPION_SHA, residual={k: v.cpu() for k,v in model.net.state_dict().items()}), target)
    receipt['adapter_sha256'] = sha(target)
    publish(args.output / 'armor-results.json', receipt)
    print(receipt, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'anchor', 'dataset', 'output'):
        parser.add_argument(name, type=Path)
    train(parser.parse_args())
