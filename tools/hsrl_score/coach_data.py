"""Build paired teaching observations from archived 37.2 start-of-decision states."""

from copy import deepcopy
import gzip
import json
from pathlib import Path

import numpy as np
import taverngym as tg

from armor_teaching import observation


IDS = {'apple': 'BG28_966', 'crew': 'PRE15_136260', 'whelp': 'PRE15_105523',
       'coin': 'BG28_810', 'brann': 'BGS_Treasures_030'}


def items(player, zone):
    return [next(iter(x['item'].values())).get('card', -1) if x.get('item') else -1
            for x in player[zone]]


def append_spell(state, player, cid):
    player['hand'].append(dict(hid=state['next_eid'], item={'Spell': {'card': cid, 'data': 0}},
                              locked=0, link=0, group=0, group_left=0, temporary=False,
                              src=0, combined=False, held=False, held_gold=0))
    state['next_eid'] += 1


def game(state):
    return tg.Game.from_json(json.dumps(state))


class Curriculum:
    def __init__(self, cases):
        self.cases = cases
        self.catalog = {c['id']: c for c in json.loads(tg.catalog_json())}
        self.ids = {k:self.catalog[v]['cid'] for k,v in IDS.items()}
        self.names = {tg.action_name(i):i for i in range(tg.N_ACTIONS)}
        self.sources = {}
        for label in ('v1.2-t1-crew-apple', 'v1.2-t3-whelp-crew-sprout'):
            self.sources[label] = json.loads((cases / label / 'snapshot.json').read_bytes())
        self.ids['whelp'] = self.sources['v1.2-t3-whelp-crew-sprout']['players'][0]['board'][0]['card']

    def record(self, out, g, seat, action, lesson, goal, seed):
        act = self.names[action]
        obs = observation(g, seat)
        if not obs[2][act] or obs[2].sum() < 2:
            return False
        out.append(dict(obs=obs, action=act, lesson=lesson, goal=goal, seed=seed))
        return True

    def find_card(self, g, seat, zone, cid):
        p = json.loads(g.state_json())['players'][seat]
        return items(p, zone).index(cid)

    def opening(self, source, seat, out, seed):
        apple, crew = self.ids['apple'], self.ids['crew']
        def buy(g, cid):
            return f'Buy({self.find_card(g, seat, "shop", cid)})'
        def play(g, cid, pos=0):
            return f'Play {{ hand: {self.find_card(g, seat, "hand", cid)}, pos: {pos} }}'
        # Both lines receive a floor on probability vs the incumbent. Positions are grouped later.
        paths = ((('buy', apple, .12), ('play', apple, .80), ('buy', crew, .72)),
                 (('buy', crew, .12), ('play', crew, .80), ('buy', apple, .72), ('hold', apple, -.25)))
        complete = []
        for route in paths:
            g = game(source)
            for verb, cid, goal in route:
                act = buy(g, cid) if verb == 'buy' else play(g, cid)
                if not g.legal_mask(seat)[self.names[act]]:
                    return
                self.record(complete, g, seat, act, 'T1', goal, seed)
                if verb != 'hold':
                    g.step(seat, self.names[act])
            if route[0][1] == apple:
                act = self.names[play(g, crew)]
                if not g.legal_mask(seat)[act]:
                    return
                g.step(seat, act)
            p = json.loads(g.state_json())['players'][seat]
            if p['gold'] != 0 or not p['board'] or p['board'][0]['card'] != crew:
                return
            if (p['board'][0]['atk'], p['board'][0]['hp']) not in ((2, 2), (3, 4)):
                return
        out.extend(complete)

    def pairing(self, source, seat, out, seed):
        crew, whelp = self.ids['crew'], self.ids['whelp']
        for first, second in ((crew, whelp), (whelp, crew)):
            g = game(source)
            for stage, cid in enumerate((first, second)):
                slot = self.find_card(g, seat, 'shop', cid)
                act = f'Buy({slot})'
                if stage or cid == crew:
                    assert self.record(out, g, seat, act, 'T3', .18 if stage == 0 else .72, seed)
                g.step(seat, self.names[act])
                hand = self.find_card(g, seat, 'hand', cid)
                g.step(seat, self.names[f'Play {{ hand: {hand}, pos: 0 }}'])
            p = json.loads(g.state_json())['players'][seat]
            assert p['gold'] == 0 and len(p['board']) == 3

    def resources(self, source, out):
        seed, turn = source['seed'], source['turn']
        seat = seed % 8
        base = source['players'][seat]
        if source['phase'] != 'Recruit' or base['pending'] or base['owed'] or base['hand_queue']:
            return
        if turn <= 4 and len(base['board']) <= 3 and not base['hand'] and not base['fodder_queue']:
            for label in ('coin', 'refresh'):
                for gold in (0, 2):
                    state = deepcopy(source)
                    p = state['players'][seat]
                    p['gold'] = gold
                    p['free_refreshes'] = int(label == 'refresh')
                    if label == 'coin':
                        append_spell(state, p, self.ids[label])
                    act = 'Refresh' if label == 'refresh' else 'Play { hand: 0, pos: 0 }'
                    g = game(state)
                    # Keep both the positive and negative cases in the same layout.
                    if gold:
                        self.record(out, g, seat, act, label, 0, seed)
                        continue
                    if not g.legal_mask(seat)[self.names[act]]:
                        continue
                    g.step(seat, self.names[act])
                    if label == 'coin':
                        if not g.legal_mask(seat)[self.names['Refresh']]:
                            continue
                        g.step(seat, self.names['Refresh'])
                    after = json.loads(g.state_json())['players'][seat]
                    if after['gold'] != 0 or after['hand'] or after['pending'] or after['board'] != p['board']:
                        continue
                    self.record(out, game(state), seat, act, label, -.15, seed)
        if turn >= 5 and len(base['hand']) <= 7:
            state = deepcopy(source)
            p = state['players'][seat]
            if self.ids['brann'] in items(p, 'hand'):
                return
            candidates = {c['cid'] for c in self.catalog.values() if 'battlecry:' in c['text'].lower()}
            has_battlecry = any(cid in candidates for cid in items(p, 'hand'))
            slot = len(p['hand'])
            append_spell(state, p, self.ids['brann'])
            self.record(out, game(state), seat, f'Play {{ hand: {slot}, pos: 0 }}', 'brann',
                        0 if has_battlecry else -.08, seed)


def pack(rows):
    x,c,m = (np.stack(xs) for xs in zip(*(row.pop('obs') for row in rows), strict=True))
    return dict(x=x, c=c, m=m, action=np.array([r['action'] for r in rows]),
                lesson=np.array([r['lesson'] for r in rows]), goal=np.array([r['goal'] for r in rows], np.float32),
                seed=np.array([r['seed'] for r in rows], np.uint64))


def natural_openings(reader, bank, records, curriculum):
    seeds = [r['seed'] for r in records]
    arena = reader.with_warbands(seeds, True, 4, bank, 7, 1, 0, 'board-replay-t1')
    actions = []
    for i,r in enumerate(records):
        g = tg.Game.from_json(arena.state_json(i))
        v = json.loads(g.view(seeds[i] % 8))['me']
        options = (v.get('pending') or {}).get('options') or v.get('choices') or []
        desired = [j for j,c in enumerate(options) if c.get('name_zh') == r['first']['hero']]
        legal = g.legal_mask(seeds[i] % 8)
        fallback = next(j for j in range(tg.N_ACTIONS) if legal[j])
        action = curriculum.names.get(f'Choose({desired[0]})', fallback) if desired else fallback
        actions.append(action if legal[action] else fallback)
    arena.step(actions)
    selected = []
    for i,seed in enumerate(seeds):
        state = json.loads(arena.state_json(i))
        seat = seed % 8
        p = state['players'][seat]
        cards = items(p, 'shop')
        if state['turn'] == 1 and p['gold'] == 3 and not p['hand'] and not p['board'] and all(
                curriculum.ids[label] in cards for label in ('apple', 'crew')):
            selected.append((state, seat, seed))
    return selected


def pair_sources(captures, late_anchor, rng):
    for source in captures:
        seat = source['seed'] % 8
        player = source['players'][seat]
        if source['turn'] != 3 or source['phase'] != 'Recruit' or player['pending'] or source['lobby_races'] & 68 != 68:
            continue
        state = deepcopy(source)
        player = state['players'][seat]
        for field in ('board','shop','hand','free_refreshes','gold','tier'):
            player[field] = deepcopy(late_anchor[field])
        for card in player['board']:
            card['eid'] = state['next_eid']
            state['next_eid'] += 1
        for entry in player['shop']:
            entry['sid'] = state['next_eid']
            if 'Minion' in entry['item']:
                entry['item']['Minion']['eid'] = entry['sid']
            state['next_eid'] += 1
        rng.shuffle(player['shop'])
        yield state, seat


def prepare(args):
    from taverngym._core import BcArena, WarbandBank

    curriculum = Curriculum(args.cases)
    receipt = json.loads((args.v6 / 'banks/train.json').read_bytes())
    records = [r for r in json.loads(args.apples.read_bytes())['rows'] if r['spell']['card'] == IDS['apple']]
    natural = natural_openings(BcArena, WarbandBank(receipt['bank']), records, curriculum)
    assert len(natural) >= 18, len(natural)
    late_anchor = curriculum.sources['v1.2-t3-whelp-crew-sprout']['players'][0]
    for split in (0,1):
        rng = np.random.default_rng(20261204 + split)
        rows = []
        games = [x for n,x in enumerate(natural) if (n % 3 == 0) == bool(split)]
        for source, seat, seed in games:
            curriculum.opening(source, seat, rows, seed)
        with gzip.open(args.dataset / f'states-{split}.jsonl.gz', 'rt', encoding='utf8') as stream:
            captures = [json.loads(line) for line in stream]
        for source in captures:
            curriculum.resources(source, rows)
        for state, seat in pair_sources(captures,late_anchor,rng):
            curriculum.pairing(state,seat,rows,state['seed'])
        print(split, len(games), Counter(r['lesson'] for r in rows), flush=True)
        np.savez_compressed(args.output/f'cases-{split}.npz', **pack(rows))


if __name__ == '__main__':
    import argparse
    from collections import Counter

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('v6','cases','apples','dataset','output'):
        parser.add_argument(name, type=Path)
    prepare(parser.parse_args())
