"""Evaluate an anchored policy on a registered global-curve holdout."""

import argparse
from collections import Counter
import gzip
from hashlib import file_digest
import importlib.util
import json
from pathlib import Path
import sys

from evaluate_global_curve import verify_curve


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def play_with_champions(runner, subset, model, bank, mode):
    """Export the final recruit board from the same arena that produced each win."""
    native = runner.BcArena
    arenas = []

    class CaptureArena:
        @staticmethod
        def with_warbands(*args):
            arena = native.with_warbands(*args)
            arenas.append(arena)
            return arena

    runner.BcArena = CaptureArena
    try:
        rows = runner.play(subset, model, bank, mode)
    finally:
        runner.BcArena = native
    arena, = arenas
    champions = []
    for index, row in enumerate(rows):
        if row['rank'] != 1:
            continue
        player = json.loads(arena.state_json(index))['players'][row['seat']]
        frame = row['rounds'][-1]
        board = player['last_board']
        assert frame['attack'] == sum(unit['atk'] for unit in board), row['seed']
        assert frame['health'] == sum(unit['hp'] for unit in board), row['seed']
        assert frame['tier'] == player['tier'], row['seed']
        trace = row['warband']
        combat = next(fight for fight in trace['focal_combats'] if fight['turn'] == frame['turn'])
        if combat['opponent'] is None:
            foe = dict(trace['curve_ghosts'])[frame['turn']]
        else:
            foe = next(foe for foe in trace['installed']
                       if (foe['turn'], foe['seat']) == (frame['turn'], combat['opponent']))
        champions.append(dict(seed=row['seed'], lobby=row['lobby'], hero=player['hero'], frame=frame,
                              board=board, foe=foe, combat=combat))
    return rows, champions


def main(args):
    import torch
    import taverngym as tg
    from taverngym._core import WarbandBank

    project = args.project.resolve()
    release_path = project / args.release
    release = read(release_path)
    field, panel = release['arena'], release['evaluation']
    runtime = project / field['runtime']
    wheel = read(runtime / 'wheel.json')
    native = runtime / 'package/taverngym/_core.abi3.so'
    assert Path(tg.__file__).resolve().parent == native.parent.resolve()
    assert sha(native) == wheel['native_sha256']
    assert sha(wheel['wheel']) == wheel['sha256'] == field['wheel_sha256']
    assert tg.build_info()['source_hash'] == field['engine'] and tg.build_is_current(str(runtime / 'source'))
    assert (tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS) in ((4707, 130, 335), (4127, 130, 335), (4131, 130, 335))

    manifest = runtime / 'pools/manifest.json'
    seed_file = runtime / panel['seed_manifest']
    assert sha(manifest) == field['pool_manifest_sha256']
    assert sha(seed_file) == panel['seed_manifest_sha256']
    frozen = read(manifest)
    assert frozen['late_source_rounds'] == field['late_source_rounds']
    sources = {}
    for split in ('train', 'holdout'):
        pool = frozen['splits'][split]
        sources[split] = {(int(t), row['seed']): row for t, turn in pool['turns'].items()
                          for row in turn['provenance']}
        assert pool['sha256'] == field[f'{split}_bank_sha256']
    split = panel.get('bank_split', 'holdout')
    if split not in ('train', 'holdout'):
        raise ValueError("Unrecognized evaluation bank")
    selected_bank = runtime / 'pools' / frozen['splits'][split]['path']
    bank_sha = field[f'{split}_bank_sha256']
    assert sha(selected_bank) == bank_sha
    donors = [{seed for _, seed in sources[s]} for s in ('train', 'holdout')]
    seeds = read(seed_file)
    assert not (donors[0] & donors[1] or {row['seed'] for row in seeds} & (donors[0] | donors[1]))
    assert len(seeds) == len({row['seed'] for row in seeds}) == panel['games']
    assert len({row['lobby'] for row in seeds}) == panel['lobbies']
    size = panel['shard_size']
    if size <= 0 or len(seeds) % size:
        raise ValueError("The registered panel must contain whole equal-sized shards")
    assert 0 <= args.index < len(seeds) // size
    subset = seeds[args.index * size:(args.index + 1) * size]

    policy = args.policy or (project / release['policy']['path'])
    expected_sha = args.policy_sha256 or release['policy']['sha256']
    assert sha(policy) == expected_sha
    loader = release['policy'].get('loader_dir') or Path(release['policy']['path']).parent
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(project / loader)]
    runner_path = runtime / 'policy_runner.py'
    assert sha(runner_path) == field['policy_runner_sha256']
    spec = importlib.util.spec_from_file_location('v13_policy_runner', runner_path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    assert torch.cuda.device_count() == 1 and 'H100' in torch.cuda.get_device_name()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    if args.main_model_only:
        state = torch.load(policy, map_location='cpu', weights_only=True)
        model = runner.make_model(state['model'], 256).eval()
        iteration = state['iteration']
    else:
        from anchored_checkpoint import load_policy

        model, (iteration, _) = load_policy(policy, runner)
    if args.policy is None:
        assert iteration == release['iteration']

    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / f'shard-{args.index}.json.gz'
    if out.exists():
        raise FileExistsError(out)
    bank = WarbandBank(str(selected_bank))
    if args.capture_champions:
        rows, champions = play_with_champions(runner, subset, model, bank, field['mode'])
    else:
        rows = runner.play(subset, model, bank, field['mode'])
    draws = verify_curve(rows, sources[split], frozen['ranges'],
                         finale_rank_lock=frozen.get('finale_rank_lock', False))
    ranks = Counter(row['rank'] for row in rows)
    points = sum(panel['placement_reward_tenths'][place - 1] * count for place, count in ranks.items())
    identity = dict(engine=field['engine'], wheel_sha256=field['wheel_sha256'], iteration=iteration,
                    seed_manifest=panel['seed_manifest_sha256'], policy=expected_sha,
                    bank=bank_sha, ghost_policy=field['ghost_policy'])
    if split == 'train':
        identity['bank_split'] = split
    if args.main_model_only:
        identity['main_model_only'] = True
    result = dict(identity=identity, rows=rows, draws=draws, hsrl_score_tenths_total=points)
    if args.capture_champions:
        assert len(champions) == ranks[1]
        result.update(champions=champions, release_sha256=sha(release_path))
    draft = out.with_suffix('.partial')
    with gzip.open(draft, 'wt', encoding='utf8', compresslevel=2) as stream:
        json.dump(result, stream)
    draft.replace(out)
    print(iteration, args.index, len(rows), points / (10 * len(rows)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('index', type=int)
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--policy-sha256')
    parser.add_argument('--release', type=Path, default=Path('deploy/37.2-v1.3.json'))
    parser.add_argument('--capture-champions', action='store_true')
    parser.add_argument('--main-model-only', action='store_true',
                        help='Use only the base model weights from the verified policy package')
    parsed = parser.parse_args()
    if (parsed.policy is None) != (parsed.policy_sha256 is None):
        parser.error('provide both --policy and --policy-sha256 for a candidate')
    main(parsed)
