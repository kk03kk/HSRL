"""Fit an isolated target-choice residual to paired, full-state branch labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from taverngym.ppo_train import inputs, make_model, model_output


def is_validation(seed):
    return hashlib.sha256(str(int(seed)).encode()).digest()[0] % 3 == 0


def fit(args):
    args.output.mkdir(parents=True, exist_ok=False)
    with args.policy.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != args.policy_sha256:
            raise ValueError("Unexpected parent policy")
    bundle = torch.load(args.policy, map_location="cpu", weights_only=True)
    model = make_model(bundle["model"], 256).eval()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    encoded = []
    handle = model.encoder.register_forward_hook(lambda module, inputs, output: encoded.append(output.detach()))
    group = model.groups["choices"]
    start = 1 + model.groups["board"][2] + model.groups["hand"][2] + model.groups["shop"][2]
    first_action = model.layout["A_CHOOSE"]
    choices = slice(first_action, first_action + group[2])
    chunks = []
    with torch.no_grad():
        for dataset in args.datasets:
            with np.load(dataset) as data:
                arrays = {k: data[k] for k in data.files}
            for begin in range(0, len(arrays["seed"]), 256):
                sl = slice(begin, begin+256)
                f, c, m = inputs(*(arrays[k][sl] for k in ("features", "cards", "mask")))
                logits = model_output(model, f, c, m, "bf16").logits[:, choices].float()
                tokens = encoded.pop()[:len(c), start:start+group[2]].float() * model.pointer_scale
                chunks.append((tokens, logits, m[:, choices].bool(), c[:, 4],
                               torch.as_tensor(arrays["original"][sl], device="cuda")-first_action,
                               torch.as_tensor(arrays["preference"][sl, choices], device="cuda"),
                               torch.tensor([is_validation(s) for s in arrays["seed"][sl]], device="cuda")))
    handle.remove()
    tokens, logits, mask, source, original, labels, valid = map(torch.cat, zip(*chunks, strict=True))
    train = ~valid
    sources = source[train & (labels > 0).any(1) & (source > 0)].unique()
    scope = torch.isin(source, sources)
    base = logits.masked_fill(~mask, -1e4)
    parent = base.argmax(1)
    row_ids = torch.arange(len(base), device="cuda")
    delta = torch.zeros(tokens.shape[-1], device="cuda", requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=0.06)
    fixed_prob = base.softmax(1)
    train_scope = scope & train
    positive = (labels > 0) & train_scope[:, None]
    protected = (labels < 0) & train_scope[:, None]
    if not positive.any() or not protected.any():
        raise ValueError("Both verified improvements and protected alternatives are needed")
    for _ in range(100):
        adjusted = base + (tokens @ delta).clamp(-6, 6) * scope[:, None]
        margin = adjusted - adjusted[row_ids, original][:, None]
        anchor = F.kl_div(adjusted[train_scope].log_softmax(1), fixed_prob[train_scope], reduction="batchmean")
        loss = (F.softplus(-margin[positive]).mean() + F.softplus(margin[protected]).mean()
                + 3 * anchor + 0.01 * delta.square().mean())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        adjusted = base + (tokens @ delta).clamp(-6, 6) * scope[:, None]
        pupil = adjusted.argmax(1)
        reports = {}
        for key, subset in (("fit", train), ("validation", valid)):
            # Only the recorded natural choice and proven alternatives have comparable outcomes.
            known = (labels != 0) | F.one_hot(original, group[2]).bool()
            comparable = known[row_ids, parent] & known[row_ids, pupil] & subset
            improvement = labels[row_ids, pupil] - labels[row_ids, parent]
            changed = (parent != pupil) & subset
            reports[key] = dict(positions=int(subset.sum()), scoped_positions=int((subset & scope).sum()),
                                changes=int(changed.sum()), confirmed_better=int((comparable & (improvement > 0)).sum()),
                                confirmed_worse=int((comparable & (improvement < 0)).sum()),
                                unclassified_changes=int((changed & (~comparable | (improvement == 0))).sum()))
    val = reports["validation"]
    eligible = (val["confirmed_better"] >= 1 and val["confirmed_worse"] == 0 and
                val["unclassified_changes"] <= .02 * val["scoped_positions"])
    path = args.output / "target-residual.pt"
    torch.save(dict(delta=delta.detach().cpu(), sources=sources.cpu(), max_logit_delta=6,
                    parent_sha256=args.policy_sha256, scope="target-only"), path)
    report = dict(parent_iteration=bundle["iteration"], parent_sha256=args.policy_sha256, splits=reports,
                  next="natural-paired-evaluation" if eligible else "retain-research-copy",
                  residual_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (args.output / "fit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("policy", type=Path)
    cli.add_argument("policy_sha256")
    cli.add_argument("output", type=Path)
    cli.add_argument("datasets", type=Path, nargs="+")
    fit(cli.parse_args())
