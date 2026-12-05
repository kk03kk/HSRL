"""Seal and load a research policy with its learned economic residual."""

import argparse
from pathlib import Path

import torch

from score import read, sha


def load_policy(path, runner):
    state = torch.load(path, map_location='cpu', weights_only=True)
    policy = state['policy']
    if policy['schema'] == 'main-model-only':
        return runner.make_model(state['model'], 256).eval(), (state['iteration'], state['meta']['source'])
    if policy['schema'] in ('unified-economy-1', 'unified-economy-2'):
        from unified_economy import UnifiedPolicy, load_head

        base = runner.make_model(state['model'], 256)
        head = load_head(base, policy)
        if policy.get('economy_boundary_width') is not None:
            from smooth_economy_boundary import SmoothEconomyBoundary

            head = SmoothEconomyBoundary(head, policy['economy_boundary_width'])
        return UnifiedPolicy(base, head).eval(), (state['iteration'], state['meta']['source'])
    if policy['schema'] != 'anchored-economy-1':
        raise ValueError('Unexpected research policy format')
    from armor_adapter import ArmorAdapter
    from economic_coach import AnchoredPolicy, Coach

    base = runner.make_model(state['model'], 256)
    guidance = Coach(ArmorAdapter(base))
    guidance.net.load_state_dict(policy['coach'], strict=True)
    guidance.parent.net.load_state_dict(policy['armor'], strict=True)
    model = AnchoredPolicy(base, guidance, policy).cuda().eval()
    return model, (state['iteration'], state['meta']['source'])


def seal(checkpoint, experiment, output):
    if output.exists():
        raise FileExistsError(output)
    experiment_config = read(experiment)
    config = experiment_config['coach']
    assert config['floor_weight'] == config['initial_weight'] > 0
    digest = sha(checkpoint)
    if output.name == 'start-policy.pt' and digest != experiment_config['parent_sha256']:
        raise ValueError('Unexpected starting checkpoint checksum')
    source = torch.load(checkpoint, map_location='cpu', weights_only=False)
    binding = {key: config[key] for key in ('floor_weight', 'pair_weight')}
    for key in ('artifact', 'armor'):
        if sha(config[key]) != config[key + '_sha256']:
            raise ValueError(f'Unexpected {key} checksum')
    binding.update(schema='anchored-economy-1', source_sha256=digest,
                   experiment_sha256=sha(experiment),
                   coach=torch.load(config['artifact'], weights_only=True, map_location='cpu')['coach'],
                   armor=torch.load(config['armor'], weights_only=True, map_location='cpu')['residual'])
    temporary = output.with_suffix('.partial')
    torch.save(dict(model=source['model'], iteration=source['iteration'],
                    meta={'source': source['meta']['source']}, policy=binding), temporary)
    temporary.replace(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'experiment', 'output'):
        parser.add_argument(name, type=Path)
    seal(**vars(parser.parse_args()))
