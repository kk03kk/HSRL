"""Restore ordinary play while learning counterfactual action timing on fresh game splits."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "high_pressure"))
from recruit_preferences import PreferenceReplay
from taverngym.entity_policy import EntityPolicy
from unified_economy_data import ACTIONS, CARDS, END


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)["model"]


def fit(args):
    if args.control_anchors is None:
        args.control_anchors = args.ordinary_train
    path = args.output
    receipt = path.with_suffix(".json")
    if path.exists() or receipt.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    device = args.device
    torch.manual_seed(2194)
    rng = np.random.default_rng(2194)
    torch.set_num_threads(4)
    old = EntityPolicy().to(device).eval()
    old.load_state_dict(weights(args.reference_policy))
    base = args.start_policy
    net = EntityPolicy().to(device).eval()
    net.load_state_dict(weights(base))
    core = PreferenceReplay(args.preferences, args.control_anchors, device)
    core.set_teacher(old)
    windows = None
    if args.resource_windows:
        windows = PreferenceReplay(args.resource_windows, args.control_anchors, device)
        windows.set_teacher(old)
    with np.load(args.conditions) as f:
        x, h, c, m, a = [torch.as_tensor(f[k], device=device) for k in ("x", "xh", "c", "m", "act")]
        tr = np.flatnonzero(~f["held"])
        dev = np.flatnonzero(f["held"])
        col = int(np.unique(f["feature"]).item())

    def inputs(i):
        return torch.cat((x[i], h[i])), c[i].repeat(2, 1), m[i].repeat(2, 1)

    def read_ordinary(tag):
        with np.load(args.ordinary_train if tag == "train" else args.ordinary_dev) as f:
            xx, cc, mm = [torch.as_tensor(f[k], device=device) for k in ("x", "c", "m")]
            times = f["t"]
        protect = mm.bool().clone()
        hand = cc[:, old.groups["hand"][1]]
        for slot in range(hand.shape[1]):
            move = ACTIONS[f"Play {{ hand: {slot}, pos: 0 }}"]
            scoped = (hand[:, slot] == CARDS["armor"] + 1) | (
                (hand[:, slot] == CARDS["coin"] + 1) & torch.tensor(times <= 4, device=device)
            )
            if windows:
                scoped |= hand[:, slot] == CARDS["apple"] + 1
            protect[:, move] &= ~scoped
        if windows:
            bankable = (xx[:, 14] > 0) & (xx[:, 12] == 0) & torch.tensor(times <= 4, device=device)
            protect[:, ACTIONS["Refresh"]] &= ~bankable
        good = protect.sum(1) > 1
        xx, cc, mm, protect = [v[good] for v in (xx, cc, mm, protect)]
        logits = core.score(old, [xx, cc, mm])
        return (xx, cc, mm), protect, logits

    with (
        np.load(args.ordinary_train) as train,
        np.load(args.ordinary_dev) as test,
        np.load(args.conditions) as cond,
    ):
        training_seeds = (
            set(train["seed"]) | set(cond["seed"][~cond["held"]]) | set(core.seed[~core.held])
        )
        dev_seeds = set(test["seed"]) | set(cond["seed"][cond["held"]]) | set(core.seed[core.held])
        if windows:
            training_seeds.update(windows.seed[~windows.held])
            dev_seeds.update(windows.seed[windows.held])
        if training_seeds & dev_seeds:
            raise ValueError("Game leakage between training and development")
    ordinary, protect, teacher = read_ordinary("train")
    held, pm, tl = read_ordinary("dev")

    def kl(z, b, p):
        oldp = (b / 2).masked_fill(~p, -1e8).log_softmax(1)
        newp = (z / 2).masked_fill(~p, -1e8).log_softmax(1)
        return (oldp.exp() * (oldp - newp)).sum(1).mean()

    @torch.no_grad()
    def measure():
        vals = []
        for sl in np.array_split(dev, max(1, (len(dev) + 47) // 48)):
            lo, hi = net(*inputs(sl)).logits.float().chunk(2)
            low = lo.argmax(1) == a[sl]
            high = hi.argmax(1) == a[sl]
            vals.append(torch.stack((low, high, low & ~high), 1))
        low, high, both = torch.cat(vals).sum(0).tolist()
        z = core.score(net, held)
        baseline = tl.masked_fill(~pm, -1e8).argmax(1)
        revised = z.masked_fill(~pm, -1e8).argmax(1)
        stats = core.metrics(net)
        return {
            "window": windows.metrics(net) if windows else {},
            "low_cast": low,
            "high_cast": high,
            "both_correct": both,
            "ordinary_same": int((baseline == revised).sum()),
            "ordinary": len(baseline),
            "ordinary_kl": float(kl(z, tl, pm)),
            "early_bad": stats["early_coin_reserve"]["bad_first"],
            "coin_purchase": stats["coin_purchase"]["good_first"],
            "shield_above": stats["shield_order"]["preferred_above"],
            "freeze_bad": stats["redundant_freeze"]["bad_first"],
        }

    print("before", measure(), flush=True)
    editable = [
        (name, p)
        for name, p in net.named_parameters()
        if name.startswith(
            (
                "encoder.layers.6.",
                "encoder.layers.7.",
                "encoder.norm.",
                "pointers.",
                "pair_context.",
                "scalar_actions.",
            )
        )
    ]
    for p in net.parameters():
        p.requires_grad_(False)
    for _, p in editable:
        p.requires_grad_(True)
    special = [
        (net.global_projection.weight, (slice(None), col)),
        (net.card_id.weight, (CARDS["armor"] + 1, slice(None))),
    ]

    def hook(ix):
        def apply(g):
            masked = torch.zeros_like(g)
            masked[ix] = g[ix]
            return masked

        return apply

    for p, ix in special:
        p.requires_grad_(True)
        p.register_hook(hook(ix))
    opt = torch.optim.AdamW(
        [
            {"params": [p for _, p in editable], "lr": 1.8e-5 if windows else 2.5e-5},
            {"params": [p for p, _ in special], "lr": 0.0008 if windows else 0.002},
        ],
        weight_decay=0,
    )
    best = None
    stored = None
    scores = []
    steps = args.steps if args.steps is not None else (720 if windows else 900)
    for step in range(steps):
        ix = rng.choice(tr, 20, replace=False)
        ar = torch.arange(len(ix), device=device)
        act = a[ix]
        od = rng.choice(len(protect), 96, replace=False)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            inp = [torch.cat([u, v[od]]) for u, v in zip(inputs(ix), ordinary)]
            z = net(*inp).logits.float()
            lo, hi = z[: 2 * len(ix)].chunk(2)
            low = lo[ar, act] - lo[:, END]
            other = hi.masked_fill(F.one_hot(act, hi.shape[1]).bool(), -1e8).detach().argmax(1)
            high = hi[ar, act] - hi[ar, other]
            armor_loss = (F.softplus((4 - low) / 2) + F.softplus((4 + high) / 2)).mean()
            preferences = core.objectives(net, rng, 4, 48)
            loss = (
                0.7 * armor_loss + 1.6 * preferences if windows else armor_loss + 2 * preferences
            ) + 12 * kl(z[2 * len(ix) :], teacher[od], protect[od])
            if windows:
                loss += 4 * windows.objectives(net, rng, 12, 32)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        if (step + 1) % 180 == 0 or step + 1 == steps:
            score = measure()
            score["step"] = step + 1
            scores.append(score)
            print(score, flush=True)
            fallback = min(score["low_cast"], len(dev) - score["high_cast"])
            if windows:
                families = (
                    "reserve_banked_refresh",
                    "apple_before_purchase",
                    "apple_unkept_terminal",
                )
                fallback = min(
                    score["window"][k]["preferred_above"] / score["window"][k]["pairs"]
                    for k in families
                )
                gate = (
                    fallback >= 0.75
                    and score["low_cast"] >= 0.68 * len(dev)
                    and score["high_cast"] <= 0.22 * len(dev)
                    and score["early_bad"] <= 16
                )
            else:
                gate = (
                    score["low_cast"] >= 0.80 * len(dev)
                    and score["high_cast"] <= 0.15 * len(dev)
                    and score["early_bad"] <= 14
                )
            gate = gate and score["coin_purchase"] >= 16
            # Prefer minimal KL on unaffected actions after passing the fixed tactical criteria.
            key = (
                int(gate),
                -score["ordinary_kl"] if gate else fallback,
                score["both_correct"],
            )
            if best is None or key > best:
                best = key
                winner = step + 1
                stored = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    ck = torch.load(base, map_location="cpu", weights_only=True)
    ck["model"] = stored
    ck["policy"] = {
        "schema": "natural-retention-correction",
        "parent_policy_sha256": digest(base),
        "step": winner,
    }
    torch.save(ck, path)
    summary = {
        "start_sha256": digest(base),
        "policy_sha256": digest(path),
        "winner": winner,
        "curve": scores,
        "gated": bool(best[0]),
        "training_conditions": len(tr),
        "development_conditions": len(dev),
        "inputs": {
            name: digest(getattr(args, name))
            for name in (
                "reference_policy",
                "preferences",
                "conditions",
                "ordinary_train",
                "ordinary_dev",
                "control_anchors",
            )
        },
    }
    if windows:
        summary["inputs"]["resource_windows"] = digest(args.resource_windows)
    receipt.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in (
        "start-policy",
        "reference-policy",
        "preferences",
        "conditions",
        "ordinary-train",
        "ordinary-dev",
        "output",
    ):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--resource-windows", type=Path)
    cli.add_argument(
        "--control-anchors", type=Path, help="Defaults to the verified ordinary training games"
    )
    cli.add_argument("--steps", type=int)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = cli.parse_args()
    if args.steps is not None and args.steps < 1:
        cli.error("steps must be positive")
    fit(args)
