import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/high_pressure"))
from recruit_order_exploration import BUFFS, ECONOMY, RecruitOrderExploration


class SmallPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.card_id = torch.nn.Embedding(8, 1)
        self.groups = {"hand": (slice(0, 6), slice(0, 3), 3, 2)}
        self.layout = dict(A_BUY=1, A_SELL=3, A_PLAY=4, A_MAGNETIZE=10, A_MOVE=13, N_POS=2)


def test_local_exploration_mass_and_gradient():
    cards = [{"id": key, "cid": index} for index, key in enumerate(sorted(BUFFS) + sorted(ECONOMY))]
    explore = RecruitOrderExploration(SmallPolicy(), cards, mixture=.25, widening=8, temperature=2)
    features = torch.tensor([[1., 0, 1, 1, 0, 0]] * 3)
    hand = torch.tensor([[1, 7, 0], [4, 7, 0], [7, 7, 0]])
    legal = torch.zeros((3, 14), dtype=torch.bool)
    legal[:, [0, 1, 4, 6, 11]] = True
    group = explore.actions(features, hand, legal)
    assert group[0].nonzero().flatten().tolist() == [4, 6, 11]
    assert group[1].nonzero().flatten().tolist() == [1, 4]
    assert not group[2].any()
    raw = torch.zeros((3, 14))
    raw[:, 4] = 48.
    raw[:, 0] = 45.
    raw.requires_grad_()
    logits = raw.masked_fill(~legal, -torch.inf)
    changed = explore.transform(logits, group)
    assert torch.equal(changed[~group], logits[~group])
    old_p, new_p = [(x / 2).softmax(1) for x in (logits, changed)]
    torch.testing.assert_close(new_p.masked_fill(group, 0), old_p.masked_fill(group, 0))
    torch.testing.assert_close((old_p * group).sum(1), (new_p * group).sum(1))
    assert old_p[0, 11] < 1e-9 and new_p[0, 11] > 1e-3
    (-new_p[0, 11].log()).backward()
    assert raw.grad.isfinite().all() and raw.grad[0, 11] < -.01
    assert not raw.grad[~legal].any() and not raw.grad[1:].any()


def test_switch_exploration_only_on_the_registered_full_checkpoint():
    from train_v13 import prepare_resume

    key = "recruit_order_exploration"
    natural = {"branch": {"policy_mode": "main-model-only"}, "lr_scale": 1}
    widened = {"branch": {**natural["branch"], key: {"mixture": .25}}, "lr_scale": 1}
    revised = {"branch": {**natural["branch"], key: {"mixture": .125}}, "lr_scale": 1}
    for old, new in ((natural, widened), (widened, natural), (widened, revised)):
        optimizer = object()
        saved = {"meta": old, "iteration": 8267, "optimizer": optimizer}
        ctx = SimpleNamespace(config=new)
        restored = prepare_resume(ctx, saved, {"iteration": 8267})
        assert restored["meta"] == new and restored["optimizer"] is optimizer and saved["meta"] == old
        with pytest.raises(AssertionError):
            prepare_resume(ctx, saved, {"iteration": 8099})
        with pytest.raises(AssertionError):
            prepare_resume(SimpleNamespace(config=dict(new, lr_scale=2)), saved, {"iteration": 8267})
