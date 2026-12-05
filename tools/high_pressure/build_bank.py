"""Build a board-only pressure candidate from the frozen v6 training bank."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hsrl_score'))
from score import publish, read, sha
from teaching_report import percentiles


# Additional per-mille pressure before the fixed track multiplier. T1–T6 stay exact.
RAMP = (0, 0, 0, 0, 0, 0, 140, 370, 620, 640, 600, 530, 530, 580, 610, 630, 630, 630, 630, 630)
LEVELS = (350, 1000, 1220)
STAT_FIELDS = ('atk', 'hp', 'max_hp', 'peak_atk', 'peak_hp')


def board_power(frame):
    return sum(card['atk'] + card['hp'] for card in frame['board'])


def levels(anchors):
    lobbies = defaultdict(list)
    for seed, (lobby, _, _) in anchors.items():
        lobbies[lobby].append(seed)
    result = {}
    for seeds in lobbies.values():
        order = sorted(seeds, key=lambda seed: sha256(f'pressure-v1:{seed}'.encode()).digest())
        tail = len(order) // 5
        result.update({seed: LEVELS[0 if i < tail else 2 if i >= len(order) - tail else 1]
                       for i, seed in enumerate(order)})
    return result


def boost(frame, ramp, level):
    if ramp == 0:
        return
    power = board_power(frame)
    # Smoothly reduce the uplift on already extreme boards, preserving their order
    # for equal track levels. This controls the new tail without flattening it.
    taper = min(1.0, 12000 / max(power, 1))
    factor = 1 + ramp * level * taper / 1_000_000
    for minion in frame['board']:
        for stat in STAT_FIELDS:
            minion[stat] = min(2**31 - 1, int(minion[stat] * factor + 0.5))


def build(parent, output, holdout):
    source = Path(parent['bank'])
    holdout_seeds = set(holdout['anchors'])
    anchors = parent['anchors']
    if anchors.keys() & holdout_seeds or parent['split'] != 'train':
        raise ValueError('Source must be the disjoint v6 training split')
    multipliers = levels(anchors)
    output.mkdir(parents=True, exist_ok=True)
    target, draft = output / 'train.jsonl', output / 'train.jsonl.partial'
    if target.exists():
        raise FileExistsError(target)
    old_hash, new_hash = sha256(), sha256()
    powers, growth, synthetic = defaultdict(list), defaultdict(list), Counter()
    seen = set()
    with source.open('rb') as inp, draft.open('wb') as out:
        header = inp.readline()
        if json.loads(header)['schema'] != 3:
            raise ValueError('Expected v6 board-only schema')
        old_hash.update(header)
        new_hash.update(header)
        out.write(header)
        for raw in inp:
            old_hash.update(raw)
            track = json.loads(raw)
            seed = str(track['seed'])
            lobby, _, natural_end = anchors[seed]
            if seed in seen or track['lobby'] != lobby or len(track['frames']) != len(RAMP):
                raise ValueError(f'Unexpected track {seed}')
            seen.add(seed)
            previous = None
            for turn, (frame, ramp) in enumerate(zip(track['frames'], RAMP, strict=True), 1):
                before = board_power(frame)
                boost(frame, ramp, multipliers[seed])
                after = board_power(frame)
                powers[turn].append(after)
                synthetic[turn] += turn > natural_end
                if previous is not None:
                    base, scaled = previous
                    if base > 0 and scaled > 0 and before > 0:
                        growth[turn].append((after / scaled) / (before / base))
                previous = before, after
            line = (json.dumps(track, separators=(',', ':')) + '\n').encode()
            out.write(line)
            new_hash.update(line)
    if old_hash.hexdigest() != parent['sha256'] or seen != anchors.keys():
        raise ValueError('Source bank differs from frozen receipt')
    draft.replace(target)
    receipt = dict(parent, bank=str(target), sha256=new_hash.hexdigest(), bytes=target.stat().st_size,
                   source_sha256=parent['sha256'], source_bank=str(source),
                   protected_holdout_sha256=holdout['sha256'],
                   pressure_per_mille=RAMP, track_level_counts=Counter(multipliers.values()),
                   turns={t: dict(n=len(p), q=percentiles(p), synthetic=synthetic[t],
                                  relative_growth_vs_v6=percentiles(growth[t]))
                          for t, p in powers.items()})
    publish(output / 'train.json', receipt)
    publish(output / 'train-arena.json', {'seven': dict(bank=str(target), mixed=True,
            seats=7, start=1, level=0, mode='board-replay-t1')})
    print(target, len(seen), receipt['sha256'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('v6', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(read(args.v6 / 'banks/train.json'), args.output.resolve(), read(args.v6 / 'banks/holdout.json'))
