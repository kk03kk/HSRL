"""Migrate a 4131-float 37.2 PPO checkpoint (such as icebreak-33929.pt) to the 37.2.2 4127-float engine."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import taverngym as tg
from taverngym.entity_policy import EntityPolicy

OLD_GLOBAL_PROJ_COLS = 78
NEW_GLOBAL_PROJ_COLS = 74

# Retained column indices from the 4131-float global slice (0..76) + budget slice (76, 77):
# Drops: 13 (minion_price), 36 (hand_queue.len), 40 (effects.len),
# 56 & 58 (constant 1.0 flags absorbed into bias via log(2)), and 76 (used_fraction).
# Keeps 77 (remaining_fraction) at new index 71; appends 0-initialized cols 72 (freezes) and 73 (moves).
KEPT_GLOBAL_COLUMNS = (
    *range(0, 13),
    *range(14, 36),
    *range(37, 40),
    *range(41, 56),
    57,
    *range(59, 76),
    77,
)
CONSTANT_ONE_COLUMNS = (56, 58)
assert len(KEPT_GLOBAL_COLUMNS) == 72


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _transform_weight_matrix(old: torch.Tensor) -> torch.Tensor:
    if old.ndim != 2 or old.shape[1] != OLD_GLOBAL_PROJ_COLS:
        raise ValueError(f"Expected [width, {OLD_GLOBAL_PROJ_COLS}], got {tuple(old.shape)}")
    new = old.new_zeros((old.shape[0], NEW_GLOBAL_PROJ_COLS))
    new[:, : len(KEPT_GLOBAL_COLUMNS)] = old[:, KEPT_GLOBAL_COLUMNS]
    return new


def _transform_bias(old_bias: torch.Tensor, old_weight: torch.Tensor) -> torch.Tensor:
    scale = math.log(2.0)  # _sym_log(1.0) == log(2.0)
    delta = torch.zeros_like(old_bias)
    for col in CONSTANT_ONE_COLUMNS:
        delta = delta + scale * old_weight[:, col].to(delta.dtype)
    return old_bias + delta


def migrate_state_dict(
    state: dict[str, torch.Tensor],
    fresh: EntityPolicy,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    if "global_projection.weight" not in state or "global_projection.bias" not in state:
        raise ValueError("Missing global_projection parameters in checkpoint model state")
    old_weight = state["global_projection.weight"]
    old_bias = state["global_projection.bias"]
    out = {k: (v.clone() if torch.is_tensor(v) else deepcopy(v)) for k, v in state.items()}
    out["global_projection.weight"] = _transform_weight_matrix(old_weight)
    out["global_projection.bias"] = _transform_bias(old_bias, old_weight)

    fresh_state = fresh.state_dict()
    for buf in ("static_cards", "rule_cards"):
        if buf in out and buf in fresh_state:
            out[buf] = fresh_state[buf].clone()

    for key, target in fresh_state.items():
        if key not in out:
            raise ValueError(f"Missing migrated state key: {key}")
        if tuple(out[key].shape) != tuple(target.shape):
            raise ValueError(
                f"Shape mismatch on {key}: migrated {tuple(out[key].shape)} != fresh {tuple(target.shape)}"
            )
    return out, old_weight


def migrate_optimizer_state(
    opt_state: dict,
    fresh: EntityPolicy,
) -> dict:
    out = deepcopy(opt_state)
    param_names = [name for name, _ in fresh.named_parameters()]
    if "global_projection.weight" not in param_names:
        raise ValueError("global_projection.weight missing from EntityPolicy parameters")
    proj_idx = param_names.index("global_projection.weight")
    state_map = out.get("state", {})
    entry = state_map.get(proj_idx)
    if entry is not None:
        for moment_key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            tensor = entry.get(moment_key)
            if torch.is_tensor(tensor):
                entry[moment_key] = _transform_weight_matrix(tensor)
    if len(state_map) != len(param_names):
        raise ValueError(
            f"Expected {len(param_names)} optimizer states, got {len(state_map)}"
        )
    return out


def _fresh_policy_from_meta(meta: dict | None) -> EntityPolicy:
    model_cfg = (meta or {}).get("model")
    return EntityPolicy(**model_cfg) if isinstance(model_cfg, dict) and model_cfg else EntityPolicy()


def migrate_checkpoint(
    source_path: Path,
    dest_path: Path,
    *,
    bundle_in: Path | None = None,
    bundle_out: Path | None = None,
) -> dict:
    dims = (tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS, tg.N_CARDS)
    if dims[:3] != (4127, 130, 335):
        raise RuntimeError(f"Expected 37.2.2 4127 engine, got {dims}")

    ckpt = torch.load(source_path, map_location="cpu", weights_only=False)
    is_training = "model" in ckpt and "optimizer" in ckpt
    model_state = ckpt["model"] if is_training else ckpt
    meta = deepcopy(ckpt.get("meta")) if isinstance(ckpt, dict) else None
    fresh = _fresh_policy_from_meta(meta)

    migrated_model, _ = migrate_state_dict(model_state, fresh)
    fresh.load_state_dict(migrated_model)

    if is_training:
        out = deepcopy(ckpt)
        out["model"] = migrated_model
        out["optimizer"] = migrate_optimizer_state(ckpt["optimizer"], fresh)
        if isinstance(out.get("meta"), dict):
            out["meta"]["source"] = tg.build_info()["source_hash"]
            out["meta"]["observations"] = [tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS]
            out["meta"]["server_rules"] = tg.server_rules_version()
            out["meta"]["game_version"] = tg.game_version()
            out["meta"]["migrated_from_37_2"] = {
                "source_checkpoint": str(source_path),
                "source_sha256": file_sha256(source_path),
                "iteration": ckpt.get("iteration"),
                "kept_global_cols": len(KEPT_GLOBAL_COLUMNS),
                "constant_one_bias_cols": list(CONSTANT_ONE_COLUMNS),
                "new_zero_cols": [72, 73],
            }
    else:
        out = migrated_model

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dest_path)

    result = {
        "source": str(source_path),
        "source_sha256": file_sha256(source_path),
        "destination": str(dest_path),
        "destination_sha256": file_sha256(dest_path),
        "training_checkpoint": is_training,
        "iteration": ckpt.get("iteration") if isinstance(ckpt, dict) else None,
        "next_game_seed": ckpt.get("next_game_seed") if isinstance(ckpt, dict) else None,
        "optimizer_states": len(out["optimizer"]["state"]) if is_training else None,
        "engine": tg.build_info()["source_hash"],
        "dims": list(dims),
    }

    if bundle_in is not None:
        if bundle_out is None:
            raise ValueError("--bundle-out is required when --bundle-in is set")
        bundle = torch.load(bundle_in, map_location="cpu", weights_only=False)
        b_out = deepcopy(bundle)
        b_out["model"] = deepcopy(migrated_model)
        if "policy" in b_out and isinstance(b_out["policy"], dict):
            b_out["policy"]["source_sha256"] = result["destination_sha256"]
            b_out["policy"]["engine"] = tg.build_info()["source_hash"]
            b_out["policy"]["observations"] = [tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS]
        bundle_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(b_out, bundle_out)
        result["bundle_out"] = str(bundle_out)
        result["bundle_out_sha256"] = file_sha256(bundle_out)

    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True, help="Input 4131-float checkpoint (.pt)")
    ap.add_argument("--dst", type=Path, required=True, help="Output 4127-float checkpoint (.pt)")
    ap.add_argument("--bundle-in", type=Path, default=None, help="Optional policy bundle to migrate")
    ap.add_argument("--bundle-out", type=Path, default=None, help="Migrated bundle output path")
    args = ap.parse_args()
    summary = migrate_checkpoint(
        args.src, args.dst, bundle_in=args.bundle_in, bundle_out=args.bundle_out
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
