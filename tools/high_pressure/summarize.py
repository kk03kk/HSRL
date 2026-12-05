"""Validate the candidate bank and summarize the paired development replays."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

from build_bank import STAT_FIELDS, board_power, read, publish, sha
from score import compare, rewards, tenths
from teaching_report import percentiles


def inspect_banks(v6, candidate):
    rows = {}
    for receipt in (v6, candidate):
        assert sha(receipt['bank']) == receipt['sha256']
    changes = Counter()
    with open(v6['bank'], 'rb') as old, open(candidate['bank'], 'rb') as new:
        assert next(old) == next(new)
        for base, scaled in zip(old, new, strict=True):
            a, b = json.loads(base), json.loads(scaled)
            assert a['seed'] == b['seed'] and a['lobby'] == b['lobby']
            assert len(a['frames']) == len(b['frames']) == 20
            for t, (f, g) in enumerate(zip(a['frames'], b['frames'], strict=True), 1):
                assert f['tier'] == g['tier'] and len(f['board']) == len(g['board'])
                p, q = board_power(f), board_power(g)
                if t <= 6:
                    assert f == g
                else:
                    for x, y in zip(f['board'], g['board'], strict=True):
                        assert x.keys() == y.keys()
                        assert all(v == y[k] for k, v in x.items() if k not in STAT_FIELDS)
                        assert all(x[k] <= y[k] for k in STAT_FIELDS)
                rows[a['seed'], t] = ((p, f['tier']), (q, g['tier']))
                changes[t] += p != q
    return rows, changes


def index_banks(assets):
    rows = defaultdict(lambda: [None, None])
    for arm, receipt in enumerate(assets):
        assert sha(receipt['bank']) == receipt['sha256']
        with open(receipt['bank'], 'rb') as stream:
            assert json.loads(next(stream))['schema'] == 3
            for line in stream:
                track = json.loads(line)
                assert len(track['frames']) == 20
                assert track['lobby'] == receipt['anchors'][str(track['seed'])][0]
                for turn, frame in enumerate(track['frames'], 1):
                    rows[track['seed'],turn][arm] = (board_power(frame), frame['tier'])
    return rows


def panel(directory, field, receipt, boards, arm, rews):
    rows, matches, turns = {}, Counter(), defaultdict(list)
    features = ('shields_lost', 'venom_kills', 'deathrattles', 'summons', 'reborns')
    for path in sorted(directory.glob(f'{field}-*.json.gz')):
        with gzip.open(path, 'rt', encoding='utf8') as stream:
            block = json.load(stream)
        assert block['iterations'] == 2424 and block['bank_sha256'] == receipt['sha256']
        matches.update(block['board_receipt'])
        for row in block['rows']:
            seed = row['seed']
            assert seed not in rows
            rows[seed] = row
            audit = row['warband']
            installed = {}
            for f in audit['installed']:
                assert boards[f['donor'], min(f['turn'], 20)][arm] == (f['power'], f['tier'])
                installed[f['turn'], f['seat']] = f
            fights = {f['turn']: f for f in audit['focal_combats']}
            for own in row['rounds']:
                t = own['turn']
                battle = fights.get(t)
                enemy = installed.get((t, battle['opponent'])) if battle else None
                turns[t].append((own, battle, enemy))

    assert len(rows) == 504
    turn_summary = {}
    for t, states in sorted(turns.items()):
        fought = [(battle, enemy) for _, battle, enemy in states if enemy is not None]
        outcomes = Counter(f['outcome'] for f, _ in fought)
        own = [o['attack'] + o['health'] for o, _, _ in states]
        q = percentiles(own)
        signature_cohort = {label: [o for (o, _, _), p in zip(states, own, strict=True)
                                    if p >= q[label] and 'signatures' in o]
                            for label in ('p75', 'p90')}
        turn_summary[t] = dict(
            reached=len(states), own=q, met=percentiles(e['power'] for _, e in fought),
            outcomes=outcomes, low_tail=signature_cohort_summary(signature_cohort['p75']),
            top_tail=signature_cohort_summary(signature_cohort['p90']),
            own_over_10000=signature_cohort_summary([o for (o, _, _), p in zip(states, own, strict=True)
                                                    if p >= 10000 and 'signatures' in o]),
            mean_loss_damage=mean(f['damage'] for f, _ in fought if f['outcome'] == 'loss')
                             if outcomes['loss'] else None,
            opponent_mechanisms={key: sum(bool((f.get('mechanism') or {}).get(key)) for f, _ in fought)
                                 for key in features},
            synthesized=sum(t > receipt['anchors'][str(e['donor'])][2] for _, e in fought))
    ranks = Counter(row['rank'] for row in rows.values())
    return rows, dict(ranks=ranks, rounds=turn_summary, board_matches=matches,
                      mean_score=mean(rews[r['rank']-1] for r in rows.values()),
                      action_budget_turns=sum(r['budget_turns'] for r in rows.values()))


def signature_cohort_summary(boards):
    return dict(n=len(boards), hammer=sum('hammer' in o['signatures'] for o in boards),
                routes=Counter(o['signatures'][0] if o['signatures'] else 'unassigned' for o in boards))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('protocol', type=Path)
    parser.add_argument('--changed-donors', action='store_true')
    args = parser.parse_args()
    protocol = read(args.protocol)
    assets = [read(path / 'banks/train.json') for path in (args.base, args.output)]
    boards, changes = (index_banks(assets), None) if args.changed_donors else inspect_banks(*assets)
    before, before_summary = panel(args.output, 'v6', assets[0], boards, 0, rewards(protocol))
    after, after_summary = panel(args.output, 'pressure', assets[1], boards, 1, rewards(protocol))
    assert set(before) == set(after)
    for seed in before:
        old, new = before[seed], after[seed]
        assert (old['seat'], old['lobby']) == (new['seat'], new['lobby'])
        hero_map = lambda row: {r['seat']: (r['donor'], r['hero']) for r in row['warband']['installed']}
        if not args.changed_donors:
            assert [r for r in old['rounds'] if r['turn'] <= 6] == [r for r in new['rounds'] if r['turn'] <= 6]
            assert hero_map(old) == hero_map(new)
            for turn in range(1, 7):
                assert [f for f in old['warband']['focal_combats'] if f['turn'] == turn] == [
                    f for f in new['warband']['focal_combats'] if f['turn'] == turn]
    paired = [[dict(panel[seed], score_tenths=tenths(protocol, panel[seed]['rank']))
               for seed in sorted(before)] for panel in (before, after)]
    publish(args.output / 'validation.json', dict(changed_boards=changes, checked_frames=len(boards),
            v6=before_summary, pressure=after_summary, score_difference=compare(protocol, *paired),
            paired_identical_through_turn=None if args.changed_donors else 6))
