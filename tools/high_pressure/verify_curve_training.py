"""Verify full-batch sampling, terminal rewards, and PPO replay before training."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import torch

from train_v13 import configure_execution, load_execution, prepare_resume, read, restore, sha


def play(ctx, first_seed, error_path):
    def capture_rng():
        return torch.random.get_rng_state(), torch.cuda.get_rng_state()

    def restore_rng(state):
        torch.random.set_rng_state(state[0])
        torch.cuda.set_rng_state(state[1])

    def collect(seeds, attempt):
        cfg = ctx.config
        path = error_path.with_stem(f'{error_path.stem}-{attempt}')
        return ctx.trainer.sample(ctx.model, first_seed, ctx.games, cfg['concurrent'], cfg['workers'],
                                  cfg['precision'], path, ('seven',), seed_groups=seeds,
                                  arena_factory=ctx.fields, temperature=ctx.arguments.temperature)

    return ctx.sample_with_turn_limit_replacement(
        collect, first_seed, ctx.games, ctx.first, ctx.spare_start, capture_rng, restore_rng)


def main(work, release, execution, single_execution=False, receipt_file="preflight.json"):
    path = work / 'training/latest.pt'
    receipt = read(work / 'resume-entry.json')
    assert sha(path) == receipt['checkpoint_sha256']
    state = torch.load(path, map_location='cpu', weights_only=False)
    arms = {}
    modes = (execution,) if single_execution else ('baseline', execution)
    for mode in modes:
        ctx = load_execution(work, release)
        assert ctx.parent['iteration'] <= state['iteration'] == receipt['iteration']
        assert ctx.config == receipt['configuration']
        assert state['next_game_seed'] == ctx.first + state['iteration'] * ctx.games
        restore(ctx, prepare_resume(ctx, state, receipt))
        applied = configure_execution(ctx, mode)
        ranks = Counter()
        measure = ctx.trainer.game_metrics

        def count_games(records):
            ranks.update(record['rank'] for record in records)
            return measure(records)

        ctx.trainer.game_metrics = count_games
        began = time.monotonic()
        batch, metrics = play(ctx, state['next_game_seed'], work / f'verify-{mode}-failure.json')
        if hasattr(ctx, 'finish_rollout'):
            ctx.finish_rollout(metrics)
        seconds = time.monotonic() - began
        ctx.trainer.game_metrics = measure
        final_rng = torch.random.get_rng_state(), torch.cuda.get_rng_state()
        assert metrics['terminal_events'] == ctx.games == 256
        assert metrics['seed_range'] == [state['next_game_seed'], state['next_game_seed'] + ctx.games]
        assert int((batch['placement'] < 0).sum() + (batch['placement'] > 7).sum()) == 0
        expected_reward = sum(count * ctx.trainer.UTILITY[rank-1] for rank, count in ranks.items())
        assert sum(ranks.values()) == ctx.games
        assert math.isclose(metrics['reward_sum'], expected_reward, abs_tol=1e-4)
        assert math.isclose(metrics['reward_sum'], ctx.games * metrics['fields']['seven']['utility'], abs_tol=1e-4)
        tensor_batch = {key: torch.from_numpy(values).to('cuda') for key, values in batch.items()}
        tensor_batch['mask'] = tensor_batch['mask'].bool()
        rows = torch.arange(len(batch['actions']), device='cuda')
        quality = ctx.trainer.policy_kl(ctx.model, tensor_batch, rows, ctx.arguments.microbatch,
                                        ctx.arguments.precision, defer_metrics=ctx.arguments.defer_metrics,
                                        temperature=ctx.arguments.temperature)
        if execution in ('core-head-graph', 'core-packed') or ctx.main_model_only:
            assert quality['log_ratio_rms'] < 1e-5 and quality['max_abs_log_ratio'] < 5e-4, quality
        else:
            assert quality['log_ratio_rms'] < 0.03 and quality['max_abs_log_ratio'] < 0.15, quality
        accepted = {key: metrics[key] for key in ('rollout_sha256', 'terminal_events', 'fields', 'reward_sum',
                                                 'seed_range', 'decisions', 'turn_limit_replacements')}
        accepted['rank_counts'] = [ranks[rank] for rank in range(1, 9)]
        if not single_execution:
            if mode == 'baseline':
                reference, expected_rng = accepted, final_rng
            else:
                assert accepted == reference
                assert all(torch.equal(a, b) for a, b in zip(expected_rng, final_rng, strict=True))
        arms[mode] = dict(execution=applied, replay=quality, sampling_seconds=seconds, **accepted)
        del ctx, tensor_batch, batch
        torch.cuda.empty_cache()
    ctx_receipt = dict(event='curve_training_preflight', iteration=state['iteration'], arms=arms,
                       train_reward=receipt['configuration']['placement_utility'],
                       source_checkpoint_sha256=receipt['checkpoint_sha256'], optimizer_updates=0)
    target = work / receipt_file
    pending = target.with_suffix('.pending')
    pending.write_text(json.dumps(ctx_receipt, indent=2) + '\n', encoding='utf8')
    pending.replace(target)
    print(json.dumps(ctx_receipt), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--execution', choices=('core-graph', 'core-head-graph', 'coalesced-eager', 'core-packed',
                                                'core-cache', 'microbatch-graph', 'v3-throughput'),
                        default='core-graph')
    parser.add_argument('--single-execution', action='store_true')
    parser.add_argument('--receipt', default='preflight.json')
    args = parser.parse_args()
    main(args.work, args.release, args.execution, args.single_execution, args.receipt)
