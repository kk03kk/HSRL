"""Verify a global-curve panel and export every champion's final board."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

from evaluate_v13 import read, sha
from report_global_curve import paired, profile, score
from score_v13 import paired_interval

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hsrl_score'))
from teaching_report import ROUTES, canonical_catalog, classify


HEADER = ('种子', '终局流派', '英雄', '有机械大厅', '回合', '酒馆等级', '总攻击', '总生命',
          '总攻血', '实遇对手总攻血', '每位随从从左至右', '磁力及附加效果从左至右')
KEYWORDS = ('嘲讽', '圣盾', '风怒', '复生', '烈毒', '剧毒', '潜行', '磁力', '超级风怒',
            '顺劈', '免疫', '攻击时免疫', '坚韧')


def load_evaluation(folder, specs, identity, size, release_sha=None):
    rows, champions, digests = {}, {}, {}
    assert len(specs) % size == 0
    for index in range(len(specs) // size):
        path = folder / f'shard-{index}.json.gz'
        with gzip.open(path, 'rt', encoding='utf8') as stream:
            shard = json.load(stream)
        assert shard['identity'] == identity
        local = {row['seed']: row for row in shard['rows']}
        panel = specs[index*size:(index+1)*size]
        assert len(shard['rows']) == len(local) == size and not (local.keys() & rows.keys())
        assert local.keys() == {spec['seed'] for spec in panel}
        for spec in panel:
            assert all(local[spec['seed']][k] == spec[k] for k in ('seat', 'lobby'))
            assert local[spec['seed']]['rank'] in range(1, 9)
        rows.update(local)
        if release_sha is not None:
            assert shard['release_sha256'] == release_sha
            retrieved = {row['seed']: row for row in shard['champions']}
            assert len(retrieved) == len(shard['champions'])
            assert retrieved.keys() == {seed for seed, row in local.items() if row['rank'] == 1}
            assert all(row['frame'] == local[seed]['rounds'][-1] for seed, row in retrieved.items())
            champions.update(retrieved)
        digests[path.name] = sha(path)
    return rows, champions, digests


def export_champions(output, champions, cards, labels):
    canonical = canonical_catalog(cards)

    def localized(index):
        card = cards[index & 0xffff]
        return card.get('name_zh') or card['name']

    def describe(unit):
        keywords = '/'.join(label for index, label in enumerate(KEYWORDS) if unit['kw'] & (1 << index))
        detail = f"{unit['tier']}本" + (f'，{keywords}' if keywords else '')
        golden = '金色' if unit['golden'] else ''
        return f"{golden}{localized(unit['card'])} {unit['atk']:,}/{unit['hp']:,}（{detail}）"

    exports = []
    for row in champions.values():
        frame, board = row['frame'], row['board']
        assert 0 < len(board) <= 7 and all(unit['kw'] >> len(KEYWORDS) == 0 for unit in board)
        assert frame['attack'] == sum(unit['atk'] for unit in board)
        assert frame['health'] == sum(unit['hp'] for unit in board)
        units = [dict(card=cards[unit['card'] & 0xffff]['id'], races=unit['races'],
                      shields=unit['shield_hits'], keywords=unit['kw'], attack=unit['atk'], health=unit['hp'])
                 for unit in board]
        terminal = dict(board=units, hero=row['hero'], turn=frame['turn'], tier=frame['tier'],
                        agrees_with_last_end=True)
        result = classify(dict(terminal=terminal, seed=row['seed'], lobby=row['lobby'], rank=1, formations=[]),
                          canonical)
        route = result['primary']
        hammer_four = 'hammer' in result['signatures'] and frame['tier'] == 4
        label = '四本硬锤' if hammer_four else labels.get(route, ROUTES[route][0])
        if route == 'hammer' and frame['tier'] < 4:
            label = '三本及以下硬锤'
        record = (row['seed'], label, localized(row['hero']), bool(row['lobby'] & 16), frame['turn'],
                  frame['tier'], frame['attack'], frame['health'], frame['attack'] + frame['health'],
                  row['foe']['power'], ' | '.join(map(describe, board)),
                  ' | '.join('、'.join(map(localized, unit['attached'])) or '—' for unit in board))
        exports.append((record, hammer_four))
    exports.sort(key=lambda item: (-item[0][8], item[0][0]))
    for name, subset in (('champions-all.tsv', [r for r, _ in exports]),
                         ('other-champions.tsv', [r for r, hammer in exports if not hammer])):
        target = output / name
        draft = target.with_suffix('.partial')
        with draft.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(HEADER)
            writer.writerows(subset)
        with draft.open(encoding='utf-8-sig', newline='') as stream:
            header, *rows = csv.reader(stream, delimiter='\t')
        assert tuple(header) == HEADER
        assert rows == [[str(value) for value in record] for record in subset]
        draft.replace(target)
    return [record for record, _ in exports]


def main(args):
    release = read(args.release)
    arena, panel = release['arena'], release['evaluation']
    assert sha(args.seeds) == panel['seed_manifest_sha256']
    specs = read(args.seeds)
    assert len({row['seed'] for row in specs}) == len(specs) == 1000
    identity = dict(engine=arena['engine'], wheel_sha256=arena['wheel_sha256'], iteration=release['iteration'],
                    seed_manifest=panel['seed_manifest_sha256'], policy=release['policy']['sha256'],
                    bank=arena['holdout_bank_sha256'], ghost_policy=arena['ghost_policy'])
    if args.endpoint:
        endpoint = read(args.endpoint)
        assert endpoint['from_iteration'] == release['iteration'] < endpoint['iteration']
        assert sha(args.endpoint.parent / 'final-policy.pt') == endpoint['policy_sha256']
        assert sha(args.endpoint.parent / 'training/latest.pt') == endpoint['checkpoint_sha256']
        assert endpoint['config']['branch']['arena_plan']['seven']['bank_sha256'] == arena['train_bank_sha256']
        identity.update(iteration=endpoint['iteration'], policy=endpoint['policy_sha256'])
    rows, champions, digests = load_evaluation(args.new, specs, identity, panel['shard_size'], sha(args.release))
    assert len(champions) == sum(row['rank'] == 1 for row in rows.values())
    baseline_receipt = read(args.previous_score)
    if args.endpoint:
        old_identity = baseline_receipt['identity']
        assert old_identity == identity | {'iteration': release['iteration'], 'policy': release['policy']['sha256']}
    else:
        old_identity = baseline_receipt['candidate_identity']
        assert all(old_identity[k] == v for k, v in identity.items() if k != 'bank')
    old_rows, _, old_digests = load_evaluation(args.previous, specs, old_identity, panel['shard_size'])

    args.output.mkdir(parents=True, exist_ok=True)
    labels = {(row['signatures'] or ['unassigned'])[0]: row['route'] for row in read(args.route_labels)}
    records = export_champions(args.output, champions, read(args.card_file)['cards'], labels)
    ranked = score(rows)
    previous = score(old_rows)
    assert ranked['ranks'].get(1, 0) == len(records)
    if args.endpoint:
        assert old_digests == baseline_receipt['shard_sha256']
        frozen_baseline = baseline_receipt.get('candidate') or baseline_receipt['v14']
        assert previous['score'] == frozen_baseline['score']
        assert {str(rank): count for rank, count in previous['ranks'].items()} == frozen_baseline['ranks']
        clusters = defaultdict(list)
        rewards = panel['placement_reward_tenths']
        for row in specs:
            seed = row['seed']
            clusters[row['lobby']].append(rewards[rows[seed]['rank']-1] - rewards[old_rows[seed]['rank']-1])
        bootstrap = panel['paired_bootstrap']
        score_pair = dict(delta=ranked['score'] - previous['score'], delta_ci95=paired_interval(
            clusters, bootstrap['resamples'], bootstrap['seed']))
        comparison = dict(candidate=ranked, baseline=previous, baseline_identity=old_identity)
    else:
        assert previous['ranks'][1] == baseline_receipt['candidate']['ranks'][0]
        score_pair = paired(old_rows, rows)
        comparison = dict(v14=ranked, v13=previous)
    summary = dict(identity=identity, shard_sha256=digests, previous_shard_sha256=old_digests, **comparison,
                   paired_win=paired(old_rows, rows, lambda r: r['rank'] == 1), paired_score=score_pair,
                   routes=Counter(r[1] for r in records).most_common(),
                   lobbies={name: score({seed:row for seed,row in rows.items() if bool(row['lobby'] & 16) == mechanical})
                            for name, mechanical in (('mechanical', True), ('no_mechanical', False))},
                   v14_profile=profile(rows), v13_profile=profile(old_rows),
                   strongest=records[:5])
    (args.output / 'results.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps(comparison | {key:summary[key] for key in ('paired_score','paired_win','routes')},
                     ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('release', 'seeds', 'new', 'previous', 'previous_score', 'card_file', 'route_labels', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--endpoint', type=Path)
    main(parser.parse_args())
