"""Verify the probabilities of the bundled policy against PPO's live wrapper."""

import argparse
from pathlib import Path
import sys

import numpy as np
import taverngym as tg
import torch

from anchored_checkpoint import load_policy
from economic_coach import apply_guidance, load_guidance
from evaluate import runner
from score import publish, read, rewards, sha
from train import FocalFields


def main(stage):
    audits = stage.parent.parent
    night = audits / '37.2-firestone-night-20261203'
    sys.path.insert(0, str(audits / '37.2-firestone-v5-20261203'))
    from ppo_firestone_night import frozen_trainer

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    trainer = frozen_trainer(night / 'ppo_train.frozen.py', read(night / '37.2-firestone-night.json'),
                             read(audits / '37.2-reward-mainline-20261202/mean/inheritance.json'))
    trainer.UTILITY = rewards(read(stage / '37.2-hsrl-score.json'))
    experiment = read(stage / 'experiment.json')
    config = experiment['coach']
    assert sha(experiment['parent']) == experiment['parent_sha256']
    assert tg.build_info()['source_hash'] == read(stage / 'focal-parity.json')['engine']
    weights = torch.load(experiment['parent'], map_location='cpu', weights_only=False)
    base = trainer.make_model(weights['model'], 256)
    bundled, _ = load_policy(stage / 'start-policy.pt', runner(audits / '37.2-firestone-v6-20261203'))
    guidance = load_guidance(config)
    original = trainer.model_output

    def advised_output(model, features, cards, legal, precision):
        output = original(model, features, cards, legal, precision)
        return apply_guidance(guidance, output, features, cards, legal,
                              config['floor_weight'], config['pair_weight'])

    trainer.model_output = advised_output
    field = FocalFields(Path(experiment['pressure_arena']))
    diagnostic_first = 3722587469000033000
    batch, stats = trainer.sample(
        base, diagnostic_first, 32, 32, 8, 'bf16', stage / 'parity-failure.json',
        ('seven',), arena_factory=field, temperature=2.,
        generator=torch.Generator(device='cuda').manual_seed(5242425),
    )
    indices = np.arange(min(4096, len(batch['actions'])))
    kwargs = dict(microbatch=512, precision='bf16', temperature=2.)
    same = trainer.policy_kl(base, batch, indices, **kwargs)
    trainer.model_output = original
    packaged = trainer.policy_kl(bundled, batch, indices, **kwargs)
    bare = trainer.policy_kl(base, batch, indices, **kwargs)
    assert stats['terminal_events'] == 32
    assert same['log_ratio_rms'] < 1e-5 and packaged['log_ratio_rms'] < 1e-5
    receipt = dict(
        games=32, decisions=len(batch['actions']), optimizer_updates=0,
        diagnostic_first=diagnostic_first, temperature=2., same=same, packaged=packaged, bare=bare,
        experiment_sha256=sha(stage / 'experiment.json'), policy_sha256=sha(stage / 'start-policy.pt'),
    )
    publish(stage / 'policy-parity.json', receipt)
    print(receipt, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=lambda p: Path(p).resolve())
    main(parser.parse_args().stage)
