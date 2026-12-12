from pathlib import Path

import numpy as np
import pytest


def test_direct_columns_preserve_old_projection_and_adam(monkeypatch):
    torch = pytest.importorskip("torch")
    tg = pytest.importorskip("taverngym")
    if tg.OBS_FLOATS != 4707:
        pytest.skip("requires direct observation build")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from migrate_direct import expand, old_inputs, transfer_optimizer

    raw = np.arange(4707, dtype=np.float32)
    keep = np.ones(4707, dtype=bool)
    keep[53:57] = False
    start = 75
    for count, width, offset in ((7, 42, 34), (40, 55, 43), (7, 11, None), (49, 42, 34)):
        for _ in range(count):
            if offset is not None:
                keep[start + offset : start + offset + 6] = False
            start += width
    assert start + 3 == 4707 and keep.sum() == 4127
    np.testing.assert_array_equal(old_inputs(raw), raw[keep])

    model = torch.nn.Module()
    saved = dict(model={}, optimizer=dict(state={}, param_groups=[dict(params=[0, 1, 2])]))
    for i, (key, width, pos, n) in enumerate(
        [
            ("global_projection", 74, 53, 4),
            ("minion_projection", 36, 34, 6),
            ("item_projection", 49, 43, 6),
        ]
    ):
        layer = torch.nn.Linear(width + n, 2, bias=False)
        model.add_module(key, layer)
        weight = torch.arange(2 * width, dtype=torch.float32).reshape(2, width)
        saved["model"][key + ".weight"] = weight
        saved["optimizer"]["state"][i] = dict(step=7, exp_avg=weight, exp_avg_sq=weight.square())
        new = expand(key + ".weight", weight, layer.weight.shape)
        assert not new[:, pos : pos + n].count_nonzero()
        assert torch.equal(torch.cat([new[:, :pos], new[:, pos + n :]], dim=1), weight)
    transfer_optimizer(saved, model)
    for i, (name, p) in enumerate(model.named_parameters()):
        state = saved["optimizer"]["state"][i]
        assert state["step"] == 7 and state["exp_avg"].shape == p.shape
        assert torch.equal(state["exp_avg"].square(), state["exp_avg_sq"])
        assert state["exp_avg"].sum() == saved["model"][name].sum()


def test_direct_manifest_keeps_both_roles_in_one_split(tmp_path, monkeypatch):
    import json
    import runpy
    import sys

    if sys.version_info < (3, 11):
        pytest.skip("hashlib.file_digest requires Python 3.11")
    path = Path(__file__).resolve().parents[1] / "tools/high_pressure/direct_bank/manifest.py"
    monkeypatch.setattr(sys, "argv", [str(path), str(tmp_path), str(tmp_path / "pools")])
    # Windows developer mode is not required to exercise the provenance contract.
    monkeypatch.setattr(Path, "symlink_to", lambda self, source: self.write_bytes(source.read_bytes()))
    for sp, seed in [("train", 2), ("holdout", 4)]:
        (tmp_path / sp).mkdir()
        rows = [dict(ranges=[[1, 20]] * 16)]
        rows += [dict(turn=t, seed=seed) for t in range(1, 17)]
        (tmp_path / sp / "base.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    runpy.run_path(str(path))
    manifest = json.loads((tmp_path / "pools/manifest.json").read_bytes())
    assert manifest["origin_overlap"] == 0
    assert manifest["splits"]["train"]["turns"]["16"]["provenance"] == [{"seed": 2}]
    with (tmp_path / "holdout/base.jsonl").open("a") as f:
        f.write(json.dumps(dict(turn=1, seed=3)) + "\n")
    with pytest.raises(AssertionError):
        runpy.run_path(str(path))
