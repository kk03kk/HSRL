"""Run the unchanged official evaluator and retain the focal terminal board."""

import argparse
import importlib.util
import gzip
import json
from pathlib import Path
import sys

import taverngym as tg


def attach_boards(rows, arena):
    card_ids = {c['cid']: c['id'] for c in json.loads(tg.catalog_json())}

    def card_name(value):
        # 37.2 serializes CardId with a 16-bit base index and instance bits.
        return card_ids[value & 0xffff]

    for episode, row in enumerate(rows):
        game = json.loads(arena.state_json(episode))
        player = game['players'][row['seat']]
        if player['placement'] != row['rank']:
            raise ValueError(f"Terminal seat or rank differs for {row['seed']}")
        board = [dict(card=card_name(m['card']), attack=m['atk'], health=m['hp'],
                      keywords=m['kw'], shields=m['shield_hits'], races=m['races'],
                      golden=m['golden'], attached=[card_name(cid) for cid in m['attached']])
                 for m in player['last_board']]
        last = row['rounds'][-1]
        verified = all(sum(m[field] for m in board) == last[field] for field in ('attack','health'))
        row['terminal'] = dict(turn=last['turn'], tier=last['tier'],
                               hero=card_name(player['hero']) if player['hero'] is not None else None,
                               board=board, agrees_with_last_end=verified)


def with_boards(module):
    original = module.play
    native = module.BcArena

    def play(specs, model, bank, mode):
        arena = None

        class CaptureArena:
            @staticmethod
            def with_warbands(*args, **kwargs):
                nonlocal arena
                arena = native.with_warbands(*args, **kwargs)
                return arena

        module.BcArena = CaptureArena
        try:
            rows = original(specs, model, bank, mode)
        finally:
            module.BcArena = native
        if arena is None:
            raise RuntimeError('The frozen evaluator did not use the witnessed arena')
        attach_boards(rows, arena)
        return rows

    module.play = play
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evaluator', type=Path)
    parser.add_argument('protocol', type=Path)
    parser.add_argument('arena', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('checkpoint_sha256')
    parser.add_argument('out', type=Path)
    parser.add_argument('shard', type=int)
    parser.add_argument('--reference', type=Path, help='Prove the existing incumbent ledger is unchanged')
    args = parser.parse_args()
    # Load the scoring helpers from the same frozen directory as evaluate.py.
    sys.path.insert(0, str(args.evaluator.parent))
    spec = importlib.util.spec_from_file_location('official_evaluator', args.evaluator)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    runner = evaluator.runner
    evaluator.runner = lambda arena: with_boards(runner(arena))
    sys.argv = [str(args.evaluator), *(str(getattr(args, key)) for key in (
        'protocol','arena','checkpoint','checkpoint_sha256','out','shard'))]
    evaluator.main()
    if args.reference:
        name = f'{args.shard:02}.json.gz'
        with gzip.open(args.out / name, 'rt') as stream:
            extended = json.load(stream)
        with gzip.open(args.reference / name, 'rt') as stream:
            existing = json.load(stream)
        mismatches = sum(not row.pop('terminal')['agrees_with_last_end'] for row in extended['rows'])
        if extended != existing:
            raise ValueError(f'Adding boards changed the frozen comparison for shard {name}')
        print(f'{name}: {len(extended["rows"])} unchanged rows; {mismatches} terminal snapshot differences', flush=True)


if __name__ == '__main__':
    main()
