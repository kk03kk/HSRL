"""Continue a registered global-curve run with the frozen PPO kernels."""

import argparse
from copy import deepcopy
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
import taverngym as tg
from taverngym._core import BcArena
from taverngym.warband import Fields

from evaluate_v13 import read, sha
from lobby_course import mask, registered_size, verify_rows


class FocalFields(Fields):
    course_size = None
    retry_seed_map = None

    def logical_seed(self, seed):
        return self.retry_seed_map.get(seed, seed) if self.retry_seed_map else seed

    def __call__(self, seeds, name, workers):
        spec = self.spec[name]
        bank = self.banks[spec['bank']][0]
        lobby = {} if self.course_size is None else dict(
            lobby_masks=[mask(self.logical_seed(s), self.course_size) for s in seeds])
        return BcArena.with_warbands(seeds, spec['mixed'], workers, bank, spec['seats'],
                                    spec['start'], spec['level'], spec['mode'],
                                    stop_at_focal_placement=True, **lobby)


def check_accelerator(properties, recipe):
    full = properties.name == 'NVIDIA H100 NVL' and properties.total_memory >= 90 * 1024**3
    if recipe.get('full_h100', True):
        if not full:
            raise ValueError(f"Full H100 NVL required by the registered recipe: {properties}")
    elif recipe.get('accelerator_profile') == 'H100-NVL-full-or-3g.47gb':
        partition = (properties.name == 'NVIDIA H100 NVL MIG 3g.47gb'
                     and properties.total_memory >= 44 * 1024**3)
        if not (full or partition):
            raise ValueError(f"Device outside the registered H100 NVL profile: {properties}")
    else:
        raise ValueError("Unrecognized accelerator profile")


def load_execution(work, release_file=None):
    project = work / 'project'
    if release_file is None:
        release_file = read(project / 'deploy/37.2-active.json')['next_training']
    if not release_file:
        raise ValueError('No next_training registered. Supply a bound continuation with --release.')
    release = read(project / release_file)
    if release.get('rebind_parent_before_training'):
        raise ValueError("Stage a continuation with a verified parent checkpoint and seed cursor first")
    training_spec = release['training']
    policy_mode = training_spec.get('policy_mode', 'guided')
    assert policy_mode in ('guided', 'main-model-only')
    main_model_only = policy_mode == 'main-model-only'
    audit_dir = project / 'artifacts/audits'
    arena = release['arena']
    runtime = project / arena['runtime']
    recipe_path = work / training_spec['recipe']
    recipe = read(recipe_path)
    plan_path = work / recipe['train_arena_plan']
    if 'recipe_sha256' in training_spec:
        assert sha(recipe_path) == training_spec['recipe_sha256']
        assert plan_path == work / training_spec['arena_plan']
        assert sha(plan_path) == training_spec['arena_plan_sha256']
    else:
        assert sha(recipe_path) == sha(runtime / training_spec['recipe'])
        assert sha(plan_path) == sha(runtime / training_spec['arena_plan'])
    wheel = read(runtime / 'wheel.json')
    native = runtime / 'package/taverngym/_core.abi3.so'
    assert Path(tg.__file__).resolve().parent == native.parent.resolve()
    assert sha(native) == wheel['native_sha256']
    assert sha(wheel['wheel']) == wheel['sha256'] == arena['wheel_sha256'] == recipe['wheel_sha256']
    assert tg.build_info()['source_hash'] == arena['engine'] == recipe['engine']
    assert tg.build_is_current(str(runtime / 'source'))
    assert (tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS) in ((4707, 130, 335), (4127, 130, 335), (4131, 130, 335))
    assert torch.cuda.device_count() == 1
    gpu = torch.cuda.get_device_properties(0)
    check_accelerator(gpu, recipe)

    fields = FocalFields(plan_path)
    assert list(fields.spec) == ['seven'] and release['training']['train_pool_fraction'] == 1.0
    assert fields.identity['seven'] == dict(bank=fields.spec['seven']['bank'], mixed=True,
        seats=7, start=1, level=0, mode=arena['mode'], bank_sha256=arena['train_bank_sha256'])
    field_root = project / arena.get('pool_root', arena['runtime'])
    fields.course_size = registered_size(release)
    if fields.course_size is not None:
        fields.identity['seven']['lobby_course'] = training_spec['lobby_course']
    assert Path(fields.spec['seven']['bank']).resolve() == (field_root / 'pools/train.jsonl').resolve()
    assert release['training']['stop_at_focal_placement'] and recipe['terminal_at_focal_placement']
    assert recipe['ghost_policy'] == arena['ghost_policy'] == 'death-turn-board'

    loader = release['policy'].get('loader_dir') or Path(release['policy']['path']).parent
    phase = project / loader
    night = audit_dir / '37.2-firestone-night-20261203'
    sys.path[:0] = [str(work), str(phase), str(audit_dir / '37.2-firestone-v5-20261203')]
    from ppo_firestone_night import frozen_trainer
    from train import same_state
    from rollout_retry import sample_with_turn_limit_replacement, spare_seed_range
    combat_retry_sha = training_spec.get('combat_retry_sha256')
    if combat_retry_sha:
        if fields.course_size is None or sha(work / 'rollout_retry.py') != combat_retry_sha:
            raise ValueError("Combat retry requires the frozen retry module and seeded lobby course")
        if Path(sys.modules['rollout_retry'].__file__).resolve() != (work / 'rollout_retry.py').resolve():
            raise ValueError("The registered retry module was not loaded")

    trainer = frozen_trainer(night / 'ppo_train.frozen.py', read(night / '37.2-firestone-night.json'),
                             read(audit_dir / '37.2-reward-mainline-20261202/mean/inheritance.json'))
    parent_path = project / release['checkpoint']
    policy_path = project / release['policy']['path']
    assert sha(parent_path) == release['checkpoint_sha256'] == recipe['parent_sha256']
    assert sha(policy_path) == release['policy']['sha256']
    parent = torch.load(parent_path, map_location='cpu', weights_only=False)
    bundle = torch.load(policy_path, map_location='cpu', weights_only=True)
    prior = parent['meta']
    assert prior['torch'] == str(torch.__version__) and prior['gpu'] == ['NVIDIA H100 NVL']
    expected_parent_recipe = dict(trainer.RECIPE)
    if recipe.get('reward_mode') == 'linear-rank' and 'natural_ppo' in recipe:
        # A full natural-PPO endpoint already carries the registered sampler and loss settings.
        for key in ('clip', 'gae_lambda', 'temperature', 'entropy', 'target_kl', 'rollback_kl'):
            expected_parent_recipe[key] = recipe['ppo_contract']['recipe'][key]
    assert prior['recipe'] == expected_parent_recipe and prior['model'] == trainer.MODEL
    if 'inherit_placement_utility' in recipe:
        assert prior['placement_utility'] == recipe['inherit_placement_utility']
        if recipe.get('reward_mode') == 'hsrl-score':
            assert recipe['train_reward'] == [points / 10 for points in release['evaluation']['placement_reward_tenths']]
        elif recipe.get('reward_mode') == 'linear-rank':
            linear_reward = [(9 - 2 * rank) / 7 for rank in range(1, 9)]
            assert recipe['train_reward'] == release['evaluation']['score_weights'] == linear_reward
        else:
            assert recipe['train_reward'] == prior['placement_utility']
        assert prior['branch']['arena_plan']['seven']['bank_sha256'] == recipe['previous_train_bank_sha256']
        assert recipe['train_bank_sha256'] == arena['train_bank_sha256']
        for section, expected in recipe['ppo_contract'].items():
            source = prior if section == 'root' else prior[section]
            assert all(source[key] == value for key, value in expected.items()), section
    assert parent['iteration'] == bundle['iteration'] == release['iteration'] == recipe['parent_iteration']
    assert parent['next_game_seed'] == int(recipe['next_game_seed']) == int(release['next_game_seed'])
    assert same_state(parent['model'], bundle['model']) and len(parent['optimizer']['state']) == 127
    assert bundle['policy']['source_sha256'] == recipe['parent_sha256']
    schema = bundle['policy']['schema']
    formats = ('anchored-economy-1', 'unified-economy-1', 'unified-economy-2')
    if main_model_only:
        formats += ('main-model-only',)
    assert schema == release['policy']['schema'] and schema in formats
    trainer.UTILITY = tuple(recipe['train_reward'])
    config = deepcopy(prior)
    config.update(source=arena['engine'], placement_utility=list(trainer.UTILITY))
    config['branch']['arena_plan'] = fields.identity
    exploration = training_spec.get('recruit_order_exploration')
    if exploration is not None:
        assert main_model_only and sha(work / 'recruit_order_exploration.py') == exploration['sha256']
        config['branch']['recruit_order_exploration'] = exploration
    else:
        config['branch'].pop('recruit_order_exploration', None)
    preference = training_spec.get('preference_replay')
    if preference is not None:
        assert main_model_only
        for file, digest in preference['files'].items():
            assert sha(work / file) == digest
        config['branch']['preference_replay'] = deepcopy(preference)
    else:
        config['branch'].pop('preference_replay', None)
    boundary_file = work / 'economy-boundary.json'
    boundary_width = read(boundary_file)['width'] if boundary_file.is_file() else None
    if main_model_only:
        assert boundary_width is None
        config['branch'].pop('economy_boundary_width', None)
        config['branch'].pop('policy_package_sha256', None)
        config['branch']['policy_mode'] = policy_mode
    elif boundary_width is not None:
        assert schema == 'unified-economy-2' and boundary_width == 2.0
        config['branch']['economy_boundary_width'] = boundary_width
    if overrides := recipe.get('natural_ppo'):
        assert main_model_only and not preference and not exploration and recipe['full_h100']
        assert config['branch']['policy_mode'] == 'main-model-only'
        assert set(overrides) == {'temperature', 'entropy', 'continuation_lr', 'target_kl',
                                  'rollback_kl', 'clip', 'gae_lambda', 'iteration_limit'}
        assert all(math.isfinite(v) for v in overrides.values())
        assert overrides['temperature'] == recipe['temperature'] > 0
        assert overrides['entropy'] >= 0 and overrides['continuation_lr'] > 0
        assert 0 <= overrides['target_kl'] < overrides['rollback_kl']
        assert 0 < overrides['clip'] < 1 and 0 < overrides['gae_lambda'] <= 1
        assert type(overrides['iteration_limit']) is int and overrides['iteration_limit'] > parent['iteration']
        config['iterations'] = overrides['iteration_limit']
        for key in ('temperature', 'entropy', 'continuation_lr', 'target_kl', 'rollback_kl'):
            config['branch'][key] = overrides[key]
        # The GAE sampler and captured PPO loss read module globals, not branch metadata.
        for key in ('clip', 'gae_lambda', 'temperature', 'entropy', 'target_kl', 'rollback_kl'):
            config['recipe'][key] = trainer.RECIPE[key] = overrides[key]
        base_game_metrics = trainer.game_metrics

        def game_metrics(records):
            metrics = base_game_metrics(records)
            if fields.course_size is not None:
                lobby_rows = ([dict(row, seed=fields.logical_seed(row['seed'])) for row in records]
                              if fields.retry_seed_map else records)
                metrics['course_counts'], metrics['lobby_counts'] = verify_rows(lobby_rows, size=fields.course_size)
            phases = {turn: dict(reached=0, tier5_plus=0) for turn in (8, 10, 12, 14)}
            for record in records:
                for frame in record['rounds']:
                    if frame['turn'] in phases:
                        phase = phases[frame['turn']]
                        phase['reached'] += 1
                        phase['tier5_plus'] += int(frame['tier'] >= 5)
            metrics['recruit_phases'] = phases
            return metrics

        trainer.game_metrics = game_metrics
    else:
        assert config['branch']['temperature'] == recipe['temperature'] == 2.0
    assert config['bc_kl_scale'] == 0 and config['actors'] == 1

    population_manifest = field_root / 'pools/manifest.json'
    seed_manifest = field_root / release['evaluation']['seed_manifest']
    assert sha(population_manifest) == arena['pool_manifest_sha256']
    assert sha(seed_manifest) == release['evaluation']['seed_manifest_sha256']
    protected = {entry if isinstance(entry, int) else entry['seed'] for entry in read(seed_manifest)}
    promotion = training_spec.get('protected_seed_manifest')
    if promotion:
        path = project / promotion['path']
        assert sha(path) == promotion['sha256']
        protected.update(entry['seed'] for entry in read(path))
    protected.update(entry['seed'] for split in read(population_manifest)['splits'].values()
                     for turn in split['turns'].values() for entry in turn['provenance'])
    first, games = config['first_seed'], config['games']
    end = first + config['iterations'] * games
    spare_start, spare_end = spare_seed_range(first, end)
    assert not any(parent['next_game_seed'] <= s < end or spare_start <= s < spare_end for s in protected)

    trainer.configure(config['seed'])
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    model = trainer.make_model(parent['model'], config['policy_batch_size'])
    original_forward = trainer.model_output
    guide = weight = pair = None
    if main_model_only:
        forward = original_forward
    elif schema != 'anchored-economy-1':
        from unified_economy import load_head

        guide = load_head(model, bundle['policy'])
        if boundary_width is not None:
            from smooth_economy_boundary import SmoothEconomyBoundary

            guide = SmoothEconomyBoundary(guide, boundary_width)
        assert bundle['policy']['parent_policy_sha256'] == release['policy']['parent_policy_sha256']
        config['branch']['policy_package_sha256'] = release['policy']['sha256']
        weight, pair = None, None

        def forward(net, x, c, legal, precision):
            return guide.apply(original_forward(net, x, c, legal, precision), x, c, legal)
    else:
        from economic_coach import apply_guidance, load_guidance

        coaching = read(phase / 'experiment.json')['coach']
        guide = load_guidance(coaching)
        weight, pair = coaching['floor_weight'], coaching['pair_weight']
        assert coaching['initial_weight'] == weight == bundle['policy']['floor_weight'] == release['policy']['floor_weight']
        assert pair == bundle['policy']['pair_weight'] == release['policy']['pair_weight']
        assert same_state({k:v.cpu() for k,v in guide.net.state_dict().items()}, bundle['policy']['coach'])
        assert same_state({k:v.cpu() for k,v in guide.parent.net.state_dict().items()}, bundle['policy']['armor'])

        def forward(net, x, c, legal, precision):
            return apply_guidance(guide, original_forward(net, x, c, legal, precision), x, c, legal, weight, pair)

    trainer.model_output = forward
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['branch']['continuation_lr'], weight_decay=0, fused=True)
    arguments = SimpleNamespace(**{k: config[k] for k in ('seed','minibatch','microbatch','precision',
        'lr_scale','bc_kl_scale','kl_check_every','resident_rollout','defer_metrics')},
        **{k: config['branch'][k] for k in ('temperature','continuation_lr','target_kl','rollback_kl')},
        entropy_coef=config['branch']['entropy'], parent=True)
    return SimpleNamespace(**locals())


def prepare_resume(ctx, saved, receipt):
    if saved['meta'] == ctx.config:
        return saved
    research_settings = ('recruit_order_exploration', 'preference_replay')
    old_branch = saved['meta']['branch']
    if any(old_branch.get(key) != ctx.config['branch'].get(key) for key in research_settings):
        expected = deepcopy(ctx.config)
        for key in research_settings:
            if key in old_branch:
                expected['branch'][key] = old_branch[key]
            else:
                expected['branch'].pop(key, None)
        assert saved['iteration'] == receipt['iteration'] and saved['meta'] == expected
        return dict(saved, meta=ctx.config)
    # A new inference boundary changes the policy distribution used for the
    # first rollout. Model, optimizer, seeds and RNGs still come from the parent.
    assert saved['iteration'] == receipt['iteration']
    expected_parent = deepcopy(ctx.config)
    assert expected_parent['branch'].pop('economy_boundary_width') == 2.0
    assert saved['meta'] == expected_parent
    return dict(saved, meta=ctx.config)


def restore(ctx, saved):
    assert saved['meta'] == ctx.config
    i = saved['iteration']
    assert len(saved['rollout_history']) == i and i >= ctx.parent['iteration']
    assert saved['next_game_seed'] == ctx.first + i * ctx.games
    ctx.model.load_state_dict(saved['model'], strict=True)
    ctx.optimizer.load_state_dict(saved['optimizer'])
    current = ctx.optimizer.state_dict()
    assert ctx.same_state(current['param_groups'], saved['optimizer']['param_groups'])
    for key, slot in current['state'].items():
        assert ctx.same_state({k:v.cpu() if torch.is_tensor(v) else v for k,v in slot.items()},
                              saved['optimizer']['state'][key])
    torch.random.set_rng_state(saved['torch_rng'])
    torch.cuda.set_rng_state(saved['cuda_rng'])
    assert torch.equal(torch.random.get_rng_state(), saved['torch_rng'])
    assert torch.equal(torch.cuda.get_rng_state(), saved['cuda_rng'])


def configure_execution(ctx, execution):
    receipt = dict(mode=execution)
    if ctx.combat_retry_sha:
        receipt['combat_retry_sha256'] = ctx.combat_retry_sha
    if ctx.recipe.get('accelerator_profile'):
        receipt['accelerator'] = dict(profile=ctx.recipe['accelerator_profile'], name=ctx.gpu.name,
                                      memory_bytes=ctx.gpu.total_memory, sm_count=ctx.gpu.multi_processor_count)
    if execution == 'v3-throughput':
        from v3_throughput import install
        install(ctx)
        for name in ('v3_throughput', 'v3_rollout_storage', 'v13_performance', 'ppo_microbatch_graph'):
            receipt[name + '_sha256'] = sha(Path(__file__).with_name(name + '.py'))
    elif execution != 'baseline':
        from v13_performance import (enable, enable_core_cache, enable_core_graph,
                                     enable_core_packed, enable_head_graph)

        acceleration = {'coalesced-eager': enable, 'core-graph': enable_core_graph,
                        'core-head-graph': enable_head_graph, 'core-packed': enable_core_packed,
                        'core-cache': enable_core_cache, 'microbatch-graph': enable_core_cache}[execution]
        acceleration(ctx)
        receipt['sha256'] = sha(Path(__file__).with_name('v13_performance.py'))
        if execution == 'microbatch-graph':
            from ppo_microbatch_graph import enable_microbatch_graph

            enable_microbatch_graph(ctx)
            receipt['microbatch_sha256'] = sha(Path(__file__).with_name('ppo_microbatch_graph.py'))
    if settings := ctx.config['branch'].get('recruit_order_exploration'):
        from recruit_order_exploration import install
        install(ctx, settings)
        receipt['recruit_order_exploration'] = settings
    if settings := ctx.config['branch'].get('preference_replay'):
        from recruit_preferences import make_rehearsal
        ctx.rehearse = make_rehearsal(ctx.work, ctx.model, settings)
        receipt['preference_replay'] = settings
    return receipt


def main(work, stage, deadline, execution="baseline", release_file=None):
    ctx = load_execution(work, release_file)
    trainer, config = ctx.trainer, ctx.config
    training = work / 'training'
    training.mkdir(exist_ok=True)
    latest = training / 'latest.pt'
    if stage == 'verify':
        assert not latest.exists()
        candidate = dict(ctx.parent, meta=config)
        restore(ctx, candidate)
        trainer.save(latest, candidate)
        checked = torch.load(latest, map_location='cpu', weights_only=False)
        assert ctx.same_state(checked['model'], ctx.parent['model'])
        assert all(ctx.same_state(checked[k], ctx.parent[k]) for k in ctx.parent if k != 'meta')
        receipt = dict(iteration=checked['iteration'], parent_sha256=ctx.recipe['parent_sha256'],
                       checkpoint_sha256=sha(latest), configuration=config, rng_restored=True,
                       native_memory_bytes=ctx.gpu.total_memory, optimizer_states=127,
                       sampled_games=0, optimizer_updates=0, verified_before_first_batch=True)
        trainer.json_file(work / 'resume-entry.json', receipt)
        trainer.emit(dict(event='restore_verified', **receipt))
        return

    receipt = read(work / 'resume-entry.json')
    assert receipt['verified_before_first_batch'] and receipt['configuration'] == config
    state = torch.load(latest, map_location='cpu', weights_only=False)
    if state['iteration'] == receipt['iteration']:
        assert sha(latest) == receipt['checkpoint_sha256']
    restore(ctx, prepare_resume(ctx, state, receipt))
    start, history = state['iteration'], state['rollout_history']
    del state
    execution_receipt = configure_execution(ctx, execution)
    games = ctx.games
    started = time.monotonic()
    cutoff = time.monotonic() + min(ctx.recipe['slurm_window_seconds'], deadline - time.time())
    assert cutoff > started + ctx.recipe['saving_reserve_seconds']
    trainer.emit(dict(event='training_start', iteration=start, gpu=ctx.gpu.name,
                      total_memory=ctx.gpu.total_memory, train_bank=ctx.arena['train_bank_sha256'],
                      placement_utility=config['placement_utility'],
                      temperature=ctx.arguments.temperature, budget_seconds=int(cutoff-started),
                      execution=execution_receipt))
    completed = start
    reserve = ctx.recipe['saving_reserve_seconds']

    def capture_rng():
        return torch.random.get_rng_state(), torch.cuda.get_rng_state()

    def restore_rng(rng):
        torch.random.set_rng_state(rng[0])
        torch.cuda.set_rng_state(rng[1])

    for i in range(start, config['iterations']):
        begun = time.monotonic()
        if cutoff - begun < reserve:
            break
        first_seed = ctx.first + i * games
        failure = training / f'failure-{i+1:03}.json'
        torch.cuda.reset_peak_memory_stats()

        def collect(seeds, attempt):
            ctx.fields.retry_seed_map = (
                {actual: logical for actual, logical in zip(seeds[0], range(first_seed, first_seed + games), strict=True)
                 if actual != logical}
                if seeds is not None and ctx.combat_retry_sha else None
            )
            path = failure if attempt == 0 else failure.with_stem(f'{failure.stem}-retry-{attempt}')
            return trainer.sample(ctx.model, first_seed, games, config['concurrent'], config['workers'],
                                  config['precision'], path, ('seven',), seed_groups=seeds,
                                  arena_factory=ctx.fields, temperature=ctx.arguments.temperature)

        batch, metrics = ctx.sample_with_turn_limit_replacement(
            collect, first_seed, games, ctx.first, ctx.spare_start, capture_rng, restore_rng,
            **({'allow_combat_cutoff': True} if ctx.combat_retry_sha else {}))
        metrics['rollout_seconds'] = time.monotonic() - begun
        assert metrics['terminal_events'] == games and metrics['seed_range'] == [first_seed, first_seed+games]
        counts = metrics['fields']['seven']['warband']
        assert counts['frames'] > 0 and counts['repeats'] == counts['live_tail_turns'] == 0
        update_start = time.monotonic()
        stats = trainer.update(ctx.model, None, ctx.optimizer, batch, ctx.arguments, i)
        if hasattr(ctx, 'rehearse'):
            stats['preference_rehearsal'] = ctx.rehearse(i + 1, batch)
        if hasattr(ctx, 'finish_rollout'):
            ctx.finish_rollout(metrics)
        metrics['update_seconds'] = time.monotonic() - update_start
        metrics['gpu_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        if hasattr(ctx, 'bucket_stats'):
            metrics['sampling_buckets'] = ctx.bucket_stats()
        if hasattr(ctx, 'release_rollout'):
            ctx.release_rollout(batch)
        del batch
        history.append(dict(rollout_sha256=metrics['rollout_sha256'], optimizer_steps=stats['optimizer_steps']))
        completed = i+1
        saving = time.monotonic()
        trainer.save(latest, dict(meta=config, iteration=completed, rollout_history=history,
                     model=ctx.model.state_dict(), optimizer=ctx.optimizer.state_dict(),
                     torch_rng=torch.random.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                     next_game_seed=first_seed+games))
        trainer.snapshot_checkpoint(latest, completed, config['snapshot_every'])
        metrics['checkpoint_seconds'] = time.monotonic()-saving
        metrics.update(train_bank_sha256=ctx.arena['train_bank_sha256'], stop_at_focal_placement=True,
                       coach_weight=ctx.weight, pair_weight=ctx.pair)
        report = dict(iteration=completed, sampling=metrics, optimization=stats)
        trainer.json_file(training / f'iteration-{completed:03}.json', report)
        trainer.emit(report)
        reserve = max(reserve, time.monotonic()-begun+20)

    assert completed > start, 'No PPO batch completed in the allotted time'
    endpoint_hash = sha(latest)
    policy = (dict(schema='main-model-only', source_sha256=endpoint_hash) if ctx.main_model_only
              else dict(ctx.bundle['policy'], source_sha256=endpoint_hash))
    if ctx.boundary_width is not None:
        policy['economy_boundary_width'] = ctx.boundary_width
    trainer.save(work / 'final-policy.pt', dict(model={k:v.detach().cpu() for k,v in ctx.model.state_dict().items()},
                 iteration=completed, meta={'source': config['source']}, policy=policy))
    report = dict(event='segment_end', from_iteration=start, iteration=completed, elapsed_seconds=time.monotonic()-started,
                  checkpoint_sha256=endpoint_hash, policy_sha256=sha(work / 'final-policy.pt'),
                  next_game_seed=ctx.first+completed*games, config=config, execution=execution_receipt)
    trainer.json_file(work / 'endpoint.json', report)
    trainer.emit(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('verify','train'))
    parser.add_argument('work', type=Path)
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--execution', choices=('baseline', 'coalesced-eager', 'core-graph', 'core-head-graph',
                                            'core-packed', 'core-cache', 'microbatch-graph', 'v3-throughput'),
                        default='baseline')
    parser.add_argument('--release', type=Path)
    args = parser.parse_args()
    if args.stage == 'train' and args.deadline is None:
        parser.error('training requires the scheduler deadline')
    main(args.work.resolve(), args.stage, args.deadline, args.execution, args.release)
