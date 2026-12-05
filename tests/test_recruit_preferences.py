from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/high_pressure"))
from recruit_preferences import PreferenceReplay


def corpus(tmp_path, **changes):
    rows = 12
    arrays = dict(
        x=np.eye(rows, dtype=np.float32),
        c=np.zeros((rows, 1), dtype=np.int32),
        m=np.tile([1, 1, 1, 0], (rows, 1)),
        seed=np.arange(rows),
        family=np.repeat(["prefer", "suppress"], 6),
        held=np.tile([False, False, False, False, False, True], 2),
        good=np.repeat([1, -1], 6),
        bad=np.repeat([-1, 0], 6),
    )
    path = tmp_path / "preferences.npz"
    np.savez(path, **(arrays | changes))
    anchor = tmp_path / "anchors.npz"
    np.savez(anchor, **{k: arrays[k] for k in ("x", "c", "m")}, seed=np.arange(rows) + 100)
    return PreferenceReplay(path, anchor, "cpu")


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[3., 0., 1., 8.]]).repeat(12, 1))

    def forward(self, x, c, m):
        return SimpleNamespace(logits=(x @ self.weight).masked_fill(~m.bool(), -1e8))


def test_rare_controls_survive_without_oversampling_the_same_game(tmp_path):
    replay = corpus(
        tmp_path,
        seed=np.array([0, 0, 0, 1, 2, 3, 4, 4, 4, 5, 6, 7]),
        family=np.array(["common"] * 10 + ["rare", "held_only"]),
    )
    selected = replay.sample(np.random.default_rng(24), 12).tolist()
    assert 10 in selected and not replay.held[selected].any()
    assert len(np.unique(replay.seed[selected])) == len(selected) == 6


def test_anchor_cannot_teach_a_held_game_even_without_a_label(tmp_path):
    corpus(tmp_path)
    path = tmp_path / "preferences.npz"
    with pytest.raises(ValueError, match="Ordinary anchor overlaps"):
        PreferenceReplay(path, path, "cpu")


def test_outcomes_dependent_on_unseen_draws_remain_diagnostic(tmp_path):
    names = np.array(["realized_sequence_gain", "realized_sequence_control", "verified"] * 4)
    replay = corpus(tmp_path, family=names)
    rows = replay.sample(np.random.default_rng(5), 12).tolist()
    assert rows and set(names[rows]) == {"verified"}
    with pytest.raises(ValueError, match="No verified directional"):
        corpus(tmp_path, family=np.repeat("realized_sequence_control", 12))


def test_rehearsal_learns_the_right_direction_and_excludes_held_games(tmp_path):
    replay = corpus(tmp_path)
    model = Policy()
    rng = np.random.default_rng(27)
    selected = replay.sample(rng, 12).tolist()
    assert not replay.held[selected].any()
    replay.set_teacher(model)
    replay.objectives(model, rng, 5, 6).backward()
    grad = model.weight.grad
    assert (grad[:5, 1] < 0).all() and (grad[6:11, 0] > 0).all()
    torch.testing.assert_close(grad[[5, 11]], torch.zeros_like(grad[[5, 11]]))
    assert not grad[:, 3].any()


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"seed": np.zeros(12)}, "both preference splits"),
        ({"good": np.full(12, 3)}, "Illegal action"),
        ({"good": np.full(12, 99)}, "outside preference vocabulary"),
        ({"m": np.tile([1, 0, 0, 0], (12, 1)), "good": np.full(12, -1)}, "legal alternative"),
    ],
)
def test_malformed_lessons_fail_before_training(tmp_path, change, reason):
    with pytest.raises(ValueError, match=reason):
        corpus(tmp_path, **change)


def test_resumed_run_admits_only_the_registered_device_profile():
    from train_v13 import check_accelerator

    full = SimpleNamespace(name="NVIDIA H100 NVL", total_memory=93 * 1024**3)
    part = SimpleNamespace(name="NVIDIA H100 NVL MIG 3g.47gb", total_memory=46 * 1024**3)
    check_accelerator(full, {"full_h100": True})
    with pytest.raises(ValueError, match="Full H100"):
        check_accelerator(part, {"full_h100": True})
    opt_in = {"full_h100": False, "accelerator_profile": "H100-NVL-full-or-3g.47gb"}
    for device in (full, part):
        check_accelerator(device, opt_in)
    with pytest.raises(ValueError, match="outside"):
        check_accelerator(SimpleNamespace(name=part.name, total_memory=12 * 1024**3), opt_in)


def test_rehearsal_can_restore_an_excessive_update_exactly(tmp_path, monkeypatch):
    import taverngym.entity_policy as model_module
    from recruit_preferences import make_rehearsal

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scalar_actions = torch.nn.Linear(12, 4, bias=False)

        def forward(self, x, c, m):
            return SimpleNamespace(logits=self.scalar_actions(x).masked_fill(~m.bool(), -1e8))

    monkeypatch.setattr(model_module, "EntityPolicy", Actor)
    corpus(tmp_path)
    with np.load(tmp_path / "preferences.npz") as f:
        arrays = {key: f[key] for key in ("x", "c", "m")}
    np.savez(tmp_path / "anchors.npz", **arrays)
    actor = Actor()
    torch.save({"model": actor.state_dict()}, tmp_path / "reference-policy.pt")
    initial_rng = torch.random.get_rng_state().clone()
    cfg = dict(seed=35, interval=2, per_family=4, anchor_batch=6, lr=2.,
               rollout_monitor=dict(rows=12, temperature=2., max_kl=0.))
    rehearse = make_rehearsal(tmp_path, actor, cfg)
    assert torch.equal(torch.random.get_rng_state(), initial_rng)
    batch = dict(features=arrays["x"], cards=arrays["c"], mask=arrays["m"], actions=np.zeros(12))
    before = actor.scalar_actions.weight.detach().clone()
    assert rehearse(1, batch) is None
    stats = rehearse(2, batch)
    assert stats["attempted_kl"] > 0 and not stats["accepted"]
    assert torch.equal(before, actor.scalar_actions.weight)
    cfg["rollout_monitor"]["max_kl"] = 1.
    assert rehearse(2, batch)["accepted"] and not torch.equal(before, actor.scalar_actions.weight)
