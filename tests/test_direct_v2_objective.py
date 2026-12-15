import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tools.high_pressure.ppo_microbatch_graph import play_group_entropy, prepare_loss_block


def test_load_contract_keeps_parent_and_child_separate():
    # The binder normally runs inside a frozen simulator on a Slurm worker.
    path = Path(__file__).resolve().parents[1] / "tools/high_pressure/direct_v2/bind_segment.py"
    tree = ast.parse(path.read_bytes())
    tree.body = [n for n in tree.body if getattr(n, "name", None) == "bind_parent_entropy"]
    ns = {}
    exec(compile(tree, str(path), "exec"), ns)
    cfg = dict(ppo_contract=dict(recipe={}, branch={}), natural_ppo=dict(entropy=.003))
    parent = dict(natural_ppo=dict(entropy=.001))
    ep = dict(config=dict(recipe=dict(entropy=.001), branch=dict(entropy=.001)))
    ns["bind_parent_entropy"](cfg, parent, ep)
    assert cfg["natural_ppo"]["entropy"] == .003
    assert all(v["entropy"] == .001 for v in cfg["ppo_contract"].values())
    ep["config"]["branch"]["entropy"] = .003
    with pytest.raises(ValueError):
        ns["bind_parent_entropy"](cfg, parent, ep)


def test_only_ordinary_positions_share_one_outcome():
    probs = torch.zeros(5, 335)
    for row, indices in zip(probs, [(46, 53), (46, 54), (174, 175), (8, 9), (166, 173)]):
        row[list(indices)] = .5
    assert play_group_entropy(probs).item() == pytest.approx(.6 * math.log(2))
    with pytest.raises(ValueError):
        play_group_entropy(probs[:, :-1])


def test_entropy_gradient_matches_grouped_softmax_with_invalid_actions():
    logits = torch.tensor([1., 2., 3., -1.], requires_grad=True)
    prob = torch.softmax(logits, 0)
    row = torch.zeros(335).scatter(0, torch.tensor([1, 46, 50, 174]), prob)
    actual = play_group_entropy(row.unsqueeze(0))
    expected = torch.distributions.Categorical(probs=torch.stack((prob[0], prob[1:3].sum(), prob[3]))).entropy()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, logits, retain_graph=True)[0],
                               torch.autograd.grad(expected, logits)[0])


def test_loss_rewrite_preserves_anchor_and_plain_mode():
    block = "entropy = -(prob * logp).sum(-1).mean()\ndistribution(ref.logits, x[2])\nloss = pg + anchor * anchor_kl"
    ctx = SimpleNamespace(recipe={}, trainer=SimpleNamespace())
    assert prepare_loss_block(block, ctx) == block
    ctx.kl_anchor = True
    ctx.recipe["entropy_objective"] = "play-group-v1"
    result = prepare_loss_block(block, ctx)
    assert "ref.logits.float() / args.temperature" in result
    assert "_play_group_entropy(prob)" in result
    assert ctx.trainer._play_group_entropy is play_group_entropy
    with pytest.raises(ValueError):
        prepare_loss_block(result, ctx)
