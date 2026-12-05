"""Run same-seed, zero-update development games and retain round board signatures."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import taverngym as tg
import torch
from taverngym._core import WarbandBank

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hsrl_score'))
from score import publish, read, sha
from teaching_report import ROUTES, diverse


FIRST_SEED = 3722587429300000000
CHAMPION_SHA = 'c518fe529807e3cf26b80b8fb67b8d1efbc4b65ca8f6f4ba04f32b2dd9ded132'


def manifest(parent, directory):
    all_v6_seeds = {r['seed'] for r in read(parent / 'bank-seeds.json')}
    for split in ('train', 'holdout'):
        all_v6_seeds.update(map(int, read(parent / f'banks/{split}.json')['anchors']))
    config = tg.hsrl_config_json()
    counts, specs = Counter(), [[], []]
    for seed in range(FIRST_SEED, FIRST_SEED + 12000):
        lobby = json.loads(tg.Game(seed, config).state_json())['lobby_races']
        index = counts[lobby]
        if index < len(specs):
            assert seed not in all_v6_seeds
            specs[index].append(dict(seed=seed, lobby=lobby, seat=seed % 8))
            counts[lobby] += 1
        if all(len(shard) == 252 for shard in specs):
            publish(directory / 'dev-seeds.json', specs)
            return
    raise ValueError('Incomplete development manifest')


class BoardCapture:
    def __init__(self, arena, catalog, specs):
        self.arena = arena
        self.catalog = catalog
        self.specs = specs
        self.last_seen = np.zeros(len(specs), np.int32)
        self.frames = [{} for _ in specs]

    def save(self, episode, turn):
        player = json.loads(self.arena.state_json(int(episode)))['players'][self.specs[episode]['seat']]
        board = player['last_board']
        present = {self.catalog[m['card'] & 0xffff] for m in board}
        shields = sum(bool(m['shield_hits'] and m['kw'] & 2) for m in board)
        routes = []
        for name, (_, _, _, groups) in ROUTES.items():
            if not groups or not all(present.intersection(group) for group in groups):
                continue
            if name in ('sanctify', 'hammer') and shields < 2:
                continue
            if name in ('tea', 'musician') and not diverse(board):
                continue
            routes.append(name)
        self.frames[episode][turn] = dict(
            attack=sum(m['atk'] for m in board), health=sum(m['hp'] for m in board),
            shields=shields, signatures=routes)

    def observe(self):
        batch = self.arena.observe()
        indices = np.frombuffer(batch[0], '<u4')
        if len(indices):
            turns = np.rint(np.frombuffer(batch[1], '<f4').reshape(len(indices), tg.OBS_FLOATS)[:, 0] * 20)
            changed = np.nonzero((turns > self.last_seen[indices]) & (self.last_seen[indices] >= 7))[0]
            for i in changed:
                self.save(indices[i], int(self.last_seen[indices[i]]))
            self.last_seen[indices] = turns
        return batch

    def finish(self, rows):
        missing, exact = 0, 0
        for index, row in enumerate(rows):
            self.save(index, row['rounds'][-1]['turn'])
            for frame in row['rounds']:
                if frame['turn'] < 7:
                    continue
                match = self.frames[index].get(frame['turn'])
                if match is None or any(match[k] != frame[k] for k in ('attack', 'health')):
                    missing += 1
                    continue
                frame['signatures'] = match['signatures']
                frame['shields'] = match['shields']
                exact += 1
        return dict(exact=exact, unmatched=missing)

    def __getattr__(self, name):
        return getattr(self.arena, name)


def validate(rows, receipt):
    anchors = receipt['anchors']
    for row in rows:
        report = row['warband']
        assert not row.get('budget_turns') or row['budget_turns'] <= len(row['rounds'])
        assert row['rank'] in range(1, 9)
        assert not any(report.get(key) for key in ('splices', 'repeats', 'live_tail_turns', 'continued_boards'))
        seats = {}
        for frame in report['installed']:
            seat = frame['seat']
            state = frame['donor'], frame['hero']
            assert anchors[str(frame['donor'])][0] == row['lobby']
            assert seat != row['seat'] and 1 <= frame['tier'] <= 7
            assert seats.setdefault(seat, state) == state
        assert len(seats) == len({state[0] for state in seats.values()}) == 7


def run(args):
    sys.path.insert(0, str(args.v6))
    import v4_evaluate as runner

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    assert sha(args.checkpoint) == CHAMPION_SHA
    assert tg.build_info()['source_hash'] == '0963576e72ab7c8a'
    assert torch.cuda.device_count() == 1
    specs = read(args.output / 'dev-seeds.json')[args.shard]
    raw_cards = read(args.catalog)['cards']
    by_id = {c['id']: c for c in raw_cards}
    catalog = {i: by_id[c.get('normal') or c['id']]['dbf'] for i, c in enumerate(raw_cards)}
    model, (iteration, _) = runner.load_model(str(args.checkpoint))
    assert iteration == 2424
    native = runner.BcArena

    fields = tuple(args.fields) if args.fields else (('v6', 'pressure') if args.shard == 0 else ('pressure', 'v6'))
    for field in fields:
        receipt = read((args.v6 if field == 'v6' else args.output) / 'banks/train.json')
        assert sha(receipt['bank']) == receipt['sha256']
        start = perf_counter()
        bank = WarbandBank(receipt['bank'])
        loaded = perf_counter()
        witness = None

        class Arena:
            @staticmethod
            def with_warbands(*params):
                nonlocal witness
                witness = BoardCapture(native.with_warbands(*params), catalog, specs)
                return witness

        runner.BcArena = Arena
        rows = runner.play(specs, model, bank, 'board-replay-t1')
        played = perf_counter()
        board_receipt = witness.finish(rows)
        validate(rows, receipt)
        path = args.output / f'{field}-{args.shard}.json.gz'
        draft = path.with_suffix('.partial')
        with gzip.open(draft, 'wt', encoding='utf-8', compresslevel=2) as stream:
            json.dump(dict(rows=rows, board_receipt=board_receipt, device=torch.cuda.get_device_name(),
                           bank_sha256=receipt['sha256'], checkpoint_sha256=CHAMPION_SHA,
                           iterations=iteration, seed_sha256=sha(args.output / 'dev-seeds.json'),
                           load_seconds=loaded - start, replay_seconds=played - loaded), stream)
        draft.replace(path)
        print(field, len(rows), board_receipt, round(played - loaded, 3), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('v6', type=lambda x: Path(x).resolve())
    parser.add_argument('output', type=lambda x: Path(x).resolve())
    parser.add_argument('catalog', type=Path, nargs='?')
    parser.add_argument('checkpoint', type=Path, nargs='?')
    parser.add_argument('shard', type=int, nargs='?')
    parser.add_argument('--fields', nargs='+', choices=('v6','pressure'))
    args = parser.parse_args()
    if args.shard is None:
        manifest(args.v6, args.output)
    else:
        run(args)
