"""Actor preference updates on verified action pairs and protected natural decisions."""

import numpy as np
import torch
import torch.nn.functional as F


class PreferenceReplay:
    def __init__(self, dataset, anchors, device):
        self.device = device
        with np.load(dataset) as f:
            self.inputs = [torch.as_tensor(f[k], device=device) for k in ("x", "c", "m")]
            self.family = f["family"]
            self.held = f["held"].astype(bool)
            self.seed = f["seed"]
            self.good, self.bad = (
                torch.as_tensor(f[k], device=device).long() for k in ("good", "bad")
            )
        with np.load(anchors) as f:
            self.anchor = [torch.as_tensor(f[k], device=device) for k in ("x", "c", "m")]
            if "seed" in f and set(f["seed"]) & set(self.seed[self.held]):
                raise ValueError("Ordinary anchor overlaps a held preference game")
        if set(self.seed[self.held]) & set(self.seed[~self.held]):
            raise ValueError("Original game appears in both preference splits")
        mask = self.inputs[2].bool()
        for actions in (self.good, self.bad):
            if ((actions < -1) | (actions >= mask.shape[1])).any():
                raise ValueError("Action outside preference vocabulary")
            rows = torch.where(actions >= 0)[0]
            if not mask[rows, actions[rows]].all():
                raise ValueError("Illegal action in preference data")
        if ((self.good == self.bad) & (self.good >= 0)).any():
            raise ValueError("A comparison requires two different actions")
        if (((self.good >= 0) | (self.bad >= 0)) & (mask.sum(1) < 2)).any():
            raise ValueError("A directional preference needs a legal alternative")
        # Held-out games never participate in gradient updates.
        self.groups = {}
        diagnostic = np.isin(self.family, ("realized_sequence_gain", "realized_sequence_control"))
        train = ~self.held & ~diagnostic
        if not ((self.good[train] >= 0) | (self.bad[train] >= 0)).any():
            raise ValueError("No verified directional training preferences")
        for family in np.unique(self.family[train]):
            by_game = {}
            for row in np.flatnonzero((self.family == family) & ~self.held):
                by_game.setdefault(self.seed[row], []).append(row)
            self.groups[family] = list(by_game.values())
        self.teacher = None

    @torch.no_grad()
    def score(self, model, inputs):
        return torch.cat(
            [
                model(*(v[i : i + 64] for v in inputs)).logits.float()
                for i in range(0, len(inputs[0]), 64)
            ]
        )

    def set_teacher(self, model):
        self.teacher = self.score(model, self.inputs)
        self.anchor_logits = self.score(model, self.anchor)

    def sample(self, rng, count):
        roots = []
        for games in self.groups.values():
            chosen = rng.choice(len(games), min(count, len(games)), replace=False)
            roots.extend(rng.choice(games[i]) for i in chosen)
        rng.shuffle(roots)
        return torch.tensor(roots, device=self.device)

    def objectives(self, model, rng, per_family, n_anchor):
        rows = self.sample(rng, per_family)
        anchor = torch.tensor(
            rng.choice(len(self.anchor[0]), n_anchor, replace=False), device=self.device
        )
        inputs = [torch.cat((v[rows], a[anchor]), dim=0) for v, a in zip(self.inputs, self.anchor)]
        logits = model(*inputs).logits.float()
        legal = inputs[2].bool()
        before = torch.cat((self.teacher[rows], self.anchor_logits[anchor]))
        good, bad = self.good[rows], self.bad[rows]
        n = len(rows)
        # Protect relative preferences among actions unaffected by a lesson.
        protect = legal.clone()
        ar = torch.arange(n, device=self.device)
        protect[ar[bad >= 0], bad[bad >= 0]] = False
        protect[ar[good >= 0], good[good >= 0]] = False
        protected = protect.any(1)
        old = (before[protected] / 2).masked_fill(~protect[protected], -1e8).log_softmax(-1)
        new = (logits[protected] / 2).masked_fill(~protect[protected], -1e8).log_softmax(-1)
        kl = (old.exp() * (old - new)).sum(1).mean()
        eligible = (good >= 0) | (bad >= 0)
        g = good[eligible]
        b = bad[eligible]
        z = logits[:n][eligible]
        idx = torch.arange(len(z), device=self.device)
        alternatives = legal[:n][eligible].clone()
        for actions in (g, b):
            valid = actions >= 0
            alternatives[idx[valid], actions[valid]] = False
        # For action suppression or encouragement, retain the teacher's best
        # available alternative as a pairwise reference, never force EndTurn.
        other = before[:n][eligible].masked_fill(~alternatives, -torch.inf).argmax(1)
        preferred = torch.where(g >= 0, g, other)
        disfavored = torch.where(b >= 0, b, other)
        margin = z[idx, preferred] - z[idx, disfavored]
        pair_loss = F.softplus((2.0 - margin) / 2).sum() / max(len(margin), 1)
        return pair_loss + 1.5 * kl

    @torch.no_grad()
    def metrics(self, model):
        test = torch.as_tensor(np.flatnonzero(self.held), device=self.device)
        z = self.score(model, [v[test] for v in self.inputs])
        out = {}
        for family in sorted(set(self.family)):
            local = torch.as_tensor(
                np.flatnonzero(self.family[self.held] == family), device=self.device
            )
            if not len(local):
                continue
            r = test[local]
            values = z[local]
            top = values.argmax(1)
            g, b = self.good[r], self.bad[r]
            i = torch.arange(len(local), device=self.device)
            pairs = (g >= 0) & (b >= 0)
            result = {
                "n": len(r),
                "bad_first": int((top == b).sum()),
                "good_first": int((top == g).sum()),
                "pairs": int(pairs.sum()),
                "preferred_above": int(
                    (values[i[pairs], g[pairs]] > values[i[pairs], b[pairs]]).sum()
                ),
            }
            if self.teacher is not None:
                result["same_as_parent"] = int((top == self.teacher[r].argmax(1)).sum())
            out[family] = result
        return out


def make_rehearsal(work, model, settings):
    """Rehearse after PPO, keeping its stored rollout ratios and Adam moments intact."""
    from taverngym.entity_policy import EntityPolicy

    device = next(model.parameters()).device
    # Constructing the comparison network initializes random CPU parameters.
    # Preserve the sampled trajectory after loading the formal checkpoint RNG.
    with torch.random.fork_rng(devices=[]):
        reference = EntityPolicy().to(device).eval()
    reference.load_state_dict(
        torch.load(work / "reference-policy.pt", map_location="cpu", weights_only=True)["model"]
    )
    replay = PreferenceReplay(work / "preferences.npz", work / "anchors.npz", device)
    replay.set_teacher(reference)
    del reference
    named = (
        "encoder.layers.6.",
        "encoder.layers.7.",
        "encoder.norm.",
        "scalar_actions.",
        "pointers.",
        "pair_context.",
    )
    parameters = [v for k, v in model.named_parameters() if k.startswith(named)]
    if not parameters:
        raise ValueError("Preference rehearsal found no actor parameters")

    def rehearse(iteration, batch=None):
        if iteration % settings["interval"]:
            return None
        rng = np.random.default_rng([settings["seed"], iteration])
        loss = replay.objectives(model, rng, settings["per_family"], settings["anchor_batch"])
        gradients = torch.autograd.grad(loss, parameters)
        norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients]))
        if not (torch.isfinite(norm) and torch.isfinite(loss)):
            raise ValueError("Nonfinite preference rehearsal")
        scale = -settings["lr"] / max(1.0, float(norm))
        report = {"loss": float(loss.detach()), "grad_norm": float(norm)}
        with torch.no_grad():
            if monitor := settings.get("rollout_monitor"):
                rows = rng.choice(
                    len(batch["actions"]),
                    min(monitor["rows"], len(batch["actions"])),
                    replace=False,
                )
                sample = [
                    torch.as_tensor(batch[key][rows], device=device)
                    for key in ("features", "cards", "mask")
                ]
                sample[2] = sample[2].bool()

                def log_probabilities():
                    with torch.autocast(
                        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                    ):
                        logits = model(*sample).logits.float()
                    return (
                        (logits / monitor["temperature"])
                        .masked_fill(~sample[2], -1e8)
                        .log_softmax(1)
                    )

                before = log_probabilities()
                backup = [p.detach().clone() for p in parameters]
            for param, grad in zip(parameters, gradients, strict=True):
                param.add_(grad, alpha=scale)
            if monitor:
                after = log_probabilities()
                divergence = (before.exp() * (before - after)).sum(1).mean()
                accepted = bool(torch.isfinite(divergence) and divergence <= monitor["max_kl"])
                if not accepted:
                    for param, saved in zip(parameters, backup, strict=True):
                        param.copy_(saved)
                report.update(
                    rollout_rows=len(rows),
                    attempted_kl=float(divergence) if torch.isfinite(divergence) else None,
                    attempted_top_changes=int((before.argmax(1) != after.argmax(1)).sum()),
                    accepted=accepted,
                )
        return report

    return rehearse
