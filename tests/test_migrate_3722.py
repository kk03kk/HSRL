import math
from pathlib import Path
import sys

import pytest
import torch


def test_migrate_3722_checkpoint_and_exact_forward_parity(tmp_path):
    tg = pytest.importorskip("taverngym")
    if tg.OBS_FLOATS != 4127:
        pytest.skip("requires built 4127-float engine")
    tools_dir = Path(__file__).resolve().parents[1] / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))

    from migrate_3722 import (
        KEPT_GLOBAL_COLUMNS,
        NEW_GLOBAL_PROJ_COLS,
        OLD_GLOBAL_PROJ_COLS,
        migrate_checkpoint,
    )
    from taverngym.entity_policy import EntityPolicy

    torch.manual_seed(3722)
    fresh = EntityPolicy()
    fresh_state = fresh.state_dict()
    width = fresh_state["global_projection.weight"].shape[0]

    # Build a realistic 4131-float parent checkpoint + full 127-tensor AdamW state.
    old_weight = torch.randn(width, OLD_GLOBAL_PROJ_COLS)
    old_bias = torch.randn(width)
    old_state = {k: v.clone() for k, v in fresh_state.items()}
    old_state["global_projection.weight"] = old_weight
    old_state["global_projection.bias"] = old_bias
    # Simulate stale card buffers in 37.2 parent checkpoint.
    old_state["static_cards"] = torch.zeros_like(fresh_state["static_cards"])
    old_state["rule_cards"] = torch.zeros_like(fresh_state["rule_cards"])

    param_names = [name for name, _ in fresh.named_parameters()]
    proj_idx = param_names.index("global_projection.weight")
    opt_state = {}
    param_ids = []
    for idx, (name, param) in enumerate(fresh.named_parameters()):
        shape = (width, OLD_GLOBAL_PROJ_COLS) if idx == proj_idx else tuple(param.shape)
        opt_state[idx] = {
            "step": torch.tensor(33929.0),
            "exp_avg": torch.randn(*shape),
            "exp_avg_sq": torch.rand(*shape) + 0.01,
        }
        param_ids.append(idx)

    feedforward = fresh_state["encoder.layers.0.linear1.weight"].shape[0]
    layers = len(fresh.encoder.layers)
    src_ckpt = {
        "meta": {"model": {"width": width, "heads": 8, "layers": layers, "feedforward": feedforward}, "observations": [4131, 130, 335]},
        "iteration": 33929,
        "next_game_seed": 999000,
        "rollout_history": [{"iteration": 33929}],
        "model": old_state,
        "optimizer": {
            "state": opt_state,
            "param_groups": [{"lr": 1e-4, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0, "amsgrad": False, "params": param_ids}],
        },
    }
    src_path = tmp_path / "icebreak-33929.pt"
    dst_path = tmp_path / "migrated-33929.pt"
    bundle_in = tmp_path / "bundle-in.pt"
    bundle_out = tmp_path / "bundle-out.pt"
    torch.save(src_ckpt, src_path)
    torch.save({"model": old_state, "policy": {"schema": "main-model-only", "source_sha256": "abc"}}, bundle_in)

    summary = migrate_checkpoint(src_path, dst_path, bundle_in=bundle_in, bundle_out=bundle_out)
    assert summary["iteration"] == 33929
    assert summary["optimizer_states"] == len(param_names) == 127

    migrated = torch.load(dst_path, map_location="cpu", weights_only=False)
    fresh.load_state_dict(migrated["model"])
    assert torch.equal(migrated["model"]["static_cards"], EntityPolicy().static_cards)
    assert torch.equal(migrated["model"]["rule_cards"], EntityPolicy().rule_cards)
    w_new = migrated["model"]["global_projection.weight"]
    assert w_new.shape == (width, NEW_GLOBAL_PROJ_COLS)
    assert torch.equal(w_new[:, 72:], torch.zeros(width, 2))
    assert torch.equal(w_new[:, :72], old_weight[:, KEPT_GLOBAL_COLUMNS])

    # Optimizer loads and steps cleanly with new shape.
    opt = torch.optim.AdamW(fresh.parameters(), lr=1e-4, weight_decay=0)
    opt.load_state_dict(migrated["optimizer"])
    assert torch.equal(migrated["optimizer"]["state"][proj_idx]["exp_avg"][:, 72:], torch.zeros(width, 2))

    # Forward linear global_projection equivalence: constant 1.0 flags absorbed into bias.
    env = tg.BattlegroundsEnv(seed=7)
    obs, _ = env.reset(seed=7)
    feat_new = torch.from_numpy(obs["features"]).unsqueeze(0)
    g_new = torch.cat((feat_new[:, fresh.global_features], feat_new[:, fresh.budget_features]), dim=-1)
    assert g_new.shape == (1, NEW_GLOBAL_PROJ_COLS)

    g_old = torch.zeros(1, OLD_GLOBAL_PROJ_COLS)
    g_old[:, KEPT_GLOBAL_COLUMNS] = g_new[:, :72]
    g_old[:, 56] = 1.0
    g_old[:, 58] = 1.0

    def symlog(x):
        return torch.sign(x) * torch.log1p(x.abs())

    new_proj = symlog(g_new) @ w_new.t() + migrated["model"]["global_projection.bias"]
    old_proj = symlog(g_old) @ old_weight.t() + old_bias
    assert torch.allclose(new_proj, old_proj, atol=1e-5, rtol=1e-5)

    # Confirm bias math matches log(2).
    assert torch.allclose(
        migrated["model"]["global_projection.bias"],
        old_bias + math.log(2.0) * (old_weight[:, 56] + old_weight[:, 58]),
        atol=1e-6,
    )
