"""Fit the three-parameter Sacred Shield timing readout from certified action pairs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
import taverngym as tg
from taverngym.entity_policy import EntityPolicy
from taverngym.ppo_train import MODEL

from shield_order_preference import action_features


def held_out(seed):
    digest = hashlib.sha256(str(int(seed)).encode()).digest()
    return int.from_bytes(digest[:4], "little") % 4 == 0


@torch.inference_mode()
def examples(model, paths):
    spell = next(c["cid"] + 1 for c in json.loads(tg.catalog_json()) if c["id"] == "BG33_817")
    groups = [model.groups[g] for g in ("hand", "board", "shop")]
    rows = []
    root_offset = 0
    for path in paths:
        with np.load(path) as data:
            pairs = data["pairs"]
            if not len(pairs):
                continue
            seed, features, cards, mask = (data[k] for k in ("seed", "features", "cards", "mask"))
        for start in range(0, len(seed), 32):
            stop = min(start + 32, len(seed))
            batch = (features[start:stop], cards[start:stop], mask[start:stop])
            logits = model(*(torch.as_tensor(v) for v in batch)).logits.float().numpy()
            design, _ = action_features(*batch, model.layout, *groups, spell)
            for root, good, bad, _ in pairs[(pairs[:, 0] >= start) & (pairs[:, 0] < stop)]:
                i = root - start
                if good == bad or not mask[root, good] or not mask[root, bad]:
                    raise ValueError(f"Invalid preference in {path} at root {root}")
                rows.append((int(seed[root]), root_offset + int(root),
                             float(logits[i, good] - logits[i, bad]), design[i, good] - design[i, bad]))
        root_offset += len(seed)
    if not rows:
        raise ValueError("No certified comparisons in the supplied files")
    return rows


def fit(rows):
    """Equalize games, then roots within each game, in the supported fit examples."""
    validation = np.array([held_out(seed) for seed, _, _, _ in rows])
    design = np.stack([x for _, _, _, x in rows]).astype(float)
    margins = np.array([m for _, _, m, _ in rows])
    supported = design.any(axis=1)
    train = ~validation & supported
    if not train.any() or not (validation & supported).any():
        raise ValueError("Supported pairs are required in both whole-game splits")
    per_root = Counter()
    game_roots = defaultdict(set)
    for (seed, root, _, _), use in zip(rows, train, strict=True):
        if use:
            per_root[root] += 1
            game_roots[seed].add(root)
    row_weights = torch.tensor([1 / (per_root[r] * len(game_roots[s]))
                                for (s, r, _, _), use in zip(rows, train, strict=True) if use], dtype=torch.double)
    x = torch.from_numpy(design[train])
    z = torch.from_numpy(margins[train])
    weight = torch.zeros(x.shape[1], dtype=torch.double, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = (row_weights * functional.softplus(-(z + x @ weight) / 2)).sum() / row_weights.sum()
        loss = loss + 1e-4 * weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    coefficients = weight.detach().numpy()
    if not np.isfinite(coefficients).all():
        raise ValueError("Nonfinite readout coefficients")
    after = margins + design @ coefficients
    splits = {}
    for label, use in (("train", ~validation), ("validation", validation)):
        splits[label] = dict(games=len({r[0] for r, v in zip(rows, use, strict=True) if v}),
                             pairs=int(use.sum()), supported=int((use & supported).sum()),
                             before_correct=int((use & (margins > 0)).sum()), after_correct=int((use & (after > 0)).sum()),
                             improved=int((use & (margins <= 0) & (after > 0)).sum()),
                             worsened=int((use & (margins > 0) & (after <= 0)).sum()))
    return dict(features=["play_shield", "magnetize_new_shield", "possible_shield_triple"],
                weights=coefficients.tolist(), splits=splits)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--pairs", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = EntityPolicy(**MODEL).eval()
    model.load_state_dict(torch.load(args.policy, map_location="cpu", weights_only=True)["model"], strict=True)
    result = fit(examples(model, args.pairs))
    result.update(policy_sha256=digest(args.policy), pair_sha256=[digest(p) for p in args.pairs],
                  source_sha256=digest(Path(__file__).with_name("shield_order_preference.py")),
                  native_engine=tg.build_info()["source_hash"])
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2)


if __name__ == "__main__":
    main()
