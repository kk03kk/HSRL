"""Fit the unified residual against verified alternatives and contextual controls."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from taverngym.entity_policy import EntityPolicy
import torch
from torch.nn import functional as F

from unified_economy import SCHEMA, UnifiedEconomy
from unified_economy_data import TAGS


PARENT_SHA256 = "683c522ef826db1d6ba307d76e05742c2559a8b37a31cd017f68a35a32f7cbfb"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare(paths, head):
    tables = [np.load(path) for path in paths]
    names = ("x", "c", "legal", "raw", "old", "split", "kind", "bad", "pref", "weight", "seed")
    data = {key: np.concatenate([table[key] for table in tables]) for key in names}
    obs = tuple(torch.from_numpy(data[k]) for k in names[:3])
    obs = (*obs[:2], obs[2].bool())
    with torch.no_grad():
        context, support = head.context(*obs, torch.from_numpy(data["raw"]))
    data["raw"] = np.where(data["legal"], data["raw"], -10000)
    data["old"] = np.where(data["legal"], data["old"], -10000)
    seeds = data.pop("seed")
    result = {key: torch.from_numpy(v) for key, v in data.items() if key not in names[:3]}
    return result | dict(legal=obs[2], context=context, support=support, seeds=seeds)


def logits(head, data, ids):
    return head.revise(data["raw"][ids], data["context"][ids],
                       tuple(x[ids] for x in data["support"]), data["legal"][ids])


def assess(head, data, ids):
    with torch.no_grad():
        selected = logits(head, data, ids)
        old = data["old"][ids]
        result = {}
        for i, kind in enumerate(TAGS):
            for source, scores in (("old", old), ("new", selected)):
                use = data["kind"][ids] == i
                ix = ids[use]
                if not len(ix):
                    continue
                argmax = scores[use].argmax(1)
                prior = old[use].argmax(1)
                bad = data["bad"][ix]
                pref = data["pref"][ix]
                result.setdefault(kind, dict(n=len(ix)))[source] = dict(
                    chooses_bad=int((argmax == bad).sum()),
                    chooses_preferred=int((argmax == pref).sum()),
                    flips_from_baseline=int((argmax != prior).sum()),
                )
        return result


def fit(head, data, fit_ids, steps, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    buckets = [fit_ids[data["kind"][fit_ids] == i].numpy() for i in range(len(TAGS))]
    opt = torch.optim.AdamW(head.parameters(), lr=0.006, weight_decay=0.0005)
    for step in range(steps):
        picked = [rng.choice(pool, size=min(n, len(pool)), replace=False)
                  for i, pool in enumerate(buckets) if len(pool)
                  for n in [150 if TAGS[i] == "control" else 48 if TAGS[i] == "opening" else 40]]
        ids = torch.from_numpy(np.concatenate(picked))
        seq = torch.arange(len(ids))
        old = data["old"][ids]
        legal = data["legal"][ids]
        new = logits(head, data, ids)
        bad, pref, kind = (data[k][ids] for k in ("bad", "pref", "kind"))
        preferred = new[seq, pref.clamp(min=0)]
        disfavored = new[seq, bad.clamp(min=0)]
        pair = bad >= 0
        unlock = (pref >= 0) & ~pair
        control = (pref < 0) & ~pair
        # Primary feedback only ranks alternatives with an observed resource advantage.
        is_armor = (kind == TAGS.index("armor_play")) | (kind == TAGS.index("armor_buy"))
        target_gap = 6 + 4 * is_armor
        priority = 1 + 0.85 * is_armor
        pair_loss = (F.softplus((target_gap[pair] - preferred[pair] + disfavored[pair]) / 2)
                     * priority[pair]).mean()
        # Legal purchases enabled by a coin should remain reachable. Soft floor, no forced pick.
        other = new.scatter(1, pref.clamp(min=0)[:, None], -10000)
        opportunity = torch.logsumexp(other[unlock] / 2, 1) - preferred[unlock] / 2
        unlock_loss = (F.softplus(opportunity + 0.6) * data["weight"][ids][unlock]).mean() if unlock.any() else 0
        drift = F.kl_div(F.log_softmax(new[control] / 2, 1),
                         F.softmax(old[control] / 2, 1), reduction="none").sum(1)
        anchor = (drift * data["weight"][ids][control]).mean()
        opening = kind == TAGS.index("opening")
        stay = F.smooth_l1_loss(new[opening][legal[opening]], old[opening][legal[opening]]) if opening.any() else 0
        penalize = (new - data["raw"][ids]).square()[legal].mean()
        loss = 3.2 * pair_loss + 1.4 * unlock_loss + 2.7 * anchor + 0.22 * stay + 0.0015 * penalize
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite residual loss at {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # Retain already-validated opening decisions inside the same forward pass.
        head.net[0].weight.grad[:32].zero_()
        head.net[0].bias.grad[:32].zero_()
        head.net[-1].weight.grad[:5].zero_()
        head.net[-1].bias.grad[:5].zero_()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 3.0)
        opt.step()
        if step % 100 == 0 or step + 1 == steps:
            print("fit", step + 1, float(loss.detach()), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("data", nargs="+", type=Path)
    cli.add_argument("--steps", type=int, default=520)
    args = cli.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20261204)
    assert digest(args.parent) == PARENT_SHA256
    source = torch.load(args.parent, map_location="cpu", weights_only=True)
    assert source["iteration"] == 3680
    old = source["policy"]
    assert (old["floor_weight"], old["pair_weight"]) == (1.0, 0.85)
    base = EntityPolicy()
    head = UnifiedEconomy(base)
    legacy = torch.nn.Module()
    legacy.net = torch.nn.Sequential(torch.nn.Linear(14, 32), torch.nn.SiLU(), torch.nn.Linear(32, 8))
    legacy.net.load_state_dict(old["coach"], strict=True)
    head.inherit_opening(legacy)
    data = prepare(args.data, head)
    train = torch.where(data["split"] == 0)[0]
    validate = torch.where(data["split"] == 1)[0]
    assert not set(data["seeds"][train.numpy()]) & set(data["seeds"][validate.numpy()])
    print("dataset", len(train), len(validate),
          {TAGS[int(k)]: v for k, v in Counter(data["kind"][train].tolist()).items()}, flush=True)
    fit(head, data, train, args.steps, 20261204)
    results = dict(schema=SCHEMA, train=len(train), validation=len(validate),
                   data=[dict(file=p.name, sha256=digest(p)) for p in args.data],
                   train_cases=assess(head, data, train), holdback_cases=assess(head, data, validate),
                   steps=args.steps, seed=20261204, incumbent_sha256=PARENT_SHA256)
    bundle = dict(model=source["model"], iteration=source["iteration"], meta=source["meta"],
                  policy=dict(schema=SCHEMA, parent_policy_sha256=PARENT_SHA256,
                              economy=head.eval().state_dict(), fit=results["data"],
                              source_sha256=json.loads((args.parent.parent / "endpoint.json").read_bytes())["checkpoint_sha256"]))
    args.output.mkdir(exist_ok=True, parents=True)
    policy = args.output / "policy.pt"
    if policy.exists():
        raise FileExistsError(policy)
    temp = args.output / "policy.partial"
    torch.save(bundle, temp)
    temp.replace(policy)
    results["sha256"] = digest(policy)
    (args.output / "fit.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    print(json.dumps(results["holdback_cases"]), flush=True)


if __name__ == "__main__":
    main()
