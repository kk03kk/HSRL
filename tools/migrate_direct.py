"""Transfer a qualified 4127-wide policy and its AdamW state to the public-counter inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import taverngym as tg
from taverngym.entity_policy import EntityPolicy

# Original column coordinates in the expanded projection. All added columns
# start with zero weight and zero Adam moments.
COLUMNS = {
    "global_projection.weight": [*range(53), *range(57, 78)],
    "minion_projection.weight": [*range(34), 40, 41],
    "item_projection.weight": [*range(43), *range(49, 55)],
    "opponent_projection.weight": list(range(11)),
}


def expand(name, tensor, shape):
    if shape == tensor.shape:
        return tensor
    columns = COLUMNS[name]
    if len(shape) != 2 or tuple(tensor.shape) != (shape[0], len(columns)):
        raise ValueError(f"Unknown old shape for {name}: {tensor.shape}")
    result = tensor.new_zeros(shape)
    result[:, columns] = tensor
    return result


def old_inputs(new):
    blocks = [
        (1, 60, [*range(53), *range(57, 60)]),
        (1, 15, list(range(15))),
        (7, 42, COLUMNS["minion_projection.weight"]),
        (40, 55, COLUMNS["item_projection.weight"]),
        (7, 11, COLUMNS["opponent_projection.weight"]),
        (49, 42, COLUMNS["minion_projection.weight"]),
        (1, 3, [0, 1, 2]),
    ]
    parts, start = [], 0
    for n, stride, idx in blocks:
        end = start + n * stride
        parts.append(new[start:end].reshape(n, stride)[:, idx].reshape(-1))
        start = end
    assert start == len(new) == 4707
    return np.concatenate(parts)


@torch.inference_mode()
def parity(old, new, samples):
    errors = []
    for raw, cards, mask in samples:

        def forward(model, vector):
            args = [torch.from_numpy(a[None].copy()) for a in (vector, cards, mask)]
            return model(*args)

        a, b = forward(old, old_inputs(raw)), forward(new, raw)
        for left, right in zip(a, b, strict=True):
            valid = torch.isfinite(left)
            assert torch.equal(valid, torch.isfinite(right))
            torch.testing.assert_close(left[valid], right[valid], rtol=2e-5, atol=2e-5)
            errors.append((left[valid] - right[valid]).abs().max().item())
        assert a.logits.argmax().item() == b.logits.argmax().item()
    return max(errors)


def probes():
    game = tg.Game(372209, tg.hsrl_config_json())
    inputs = []
    for _ in range(1000):
        for seat in range(8):
            if game.needs_action(seat):
                if seat == 0 and len(inputs) < 32:
                    floats, cards = game.observe(seat)
                    inputs.append(
                        (
                            np.frombuffer(floats, "<f4"),
                            np.frombuffer(cards, "<i4"),
                            np.frombuffer(game.legal_mask(seat), "u1").astype(bool),
                        )
                    )
                game.step(seat, game.bot_action(seat))
        if len(inputs) == 32:
            return inputs
    raise ValueError("Unable to produce opening and recruit probes")


def transfer_optimizer(checkpoint, new):
    opt = checkpoint["optimizer"]
    names = list(new.named_parameters())
    ids = [index for group in opt["param_groups"] for index in group["params"]]
    assert len(set(ids)) == len(ids) == len(names) and set(ids) == set(opt["state"])
    for index, (name, param) in zip(ids, names, strict=True):
        moment = opt["state"][index]
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key in moment:
                assert moment[key].shape == checkpoint["model"][name].shape
                moment[key] = expand(name, moment[key], param.shape)


def migrate(src, dest):
    assert (tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS) == (4707, 130, 335)
    saved = torch.load(src, map_location="cpu", weights_only=False)
    meta = saved["meta"]
    assert meta["observations"] == [4127, 130, 335]
    assert meta["server_rules"] == tg.server_rules_version()
    assert meta["source"] in {"53d4342d65c4f5e0", "33aa445f1ed242f0"}
    new = EntityPolicy(**meta["model"]).eval()
    layout = dict(tg.layout(), GLOBAL_F=56, MINION_F=36, ITEM_F=49)
    with patch("taverngym.entity_policy.layout", return_value=layout):
        old = EntityPolicy(**meta["model"]).eval()
    state = saved["model"]
    old.load_state_dict(state, strict=True)
    for key in ("static_cards", "rule_cards"):
        assert torch.equal(new.state_dict()[key], state[key]), key
    transfer_optimizer(saved, new)
    saved["model"] = {k: expand(k, state[k], v.shape) for k, v in new.state_dict().items()}
    new.load_state_dict(saved["model"], strict=True)
    samples = probes()
    error = parity(old, new, samples)
    meta.update(source=tg.build_info()["source_hash"], observations=[4707, 130, 335])
    with dest.open("xb") as f:
        torch.save(saved, f)
    report = dict(
        iteration=saved["iteration"],
        probes=len(samples),
        max_error=error,
        next_game_seed=saved["next_game_seed"],
        engine=meta["source"],
        parent_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
    )
    dest.with_suffix(".migration.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    migrate(args.source, args.dest)
