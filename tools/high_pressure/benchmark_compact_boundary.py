"""Check sampled scores, gradients and same-device latency of sparse corrections."""

import argparse
import gzip
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from taverngym.ppo_train import make_model

from smooth_economy_boundary import SmoothEconomyBoundary
from unified_economy import load_head
from unified_economy_data import game, obs
from v13_performance import PolicyGraph


def observations(path):
    samples = []
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row["state"]["phase"] == "Recruit":
                samples.append(obs(game(row["state"]), row["seat"]))
            if len(samples) == 256:
                break
    assert len(samples) == 256
    return tuple(torch.from_numpy(np.stack(field)).cuda() for field in zip(*samples, strict=True))


def gradients(head, batch, logits, shifted=False):
    legal = batch[-1].bool()
    scores = logits.detach().clone()
    if shifted:
        scores = scores + torch.linspace(-2, 2, scores.shape[1], device=scores.device)
    scores.requires_grad_(True)
    revised = head.apply_logits(*batch, scores)
    loss = revised.masked_fill(~legal, 0).square().mean()
    gradient, = torch.autograd.grad(loss, scores)
    return revised.detach(), gradient


def timed(graph, batch, repeats):
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    for _ in range(repeats):
        graph(batch)
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / repeats


def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    endpoint = json.loads(args.endpoint.read_bytes())
    with args.policy.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == endpoint["policy_sha256"]
    data = torch.load(args.policy, map_location="cpu", weights_only=True)
    width = data["policy"]["economy_boundary_width"]
    assert data["iteration"] == endpoint["iteration"] and width == 2
    model = make_model(data["model"], 256)
    head = load_head(model, data["policy"])
    candidates = {"current": SmoothEconomyBoundary(head, width),
                  "compact": SmoothEconomyBoundary(head, width, compact=True)}
    batch = observations(args.snapshots)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(*batch).logits
    tests = []
    for shift in (False, True):
        a, b = (gradients(arm, batch, logits, shifted=shift) for arm in candidates.values())
        legal = batch[-1].bool()
        torch.testing.assert_close(a[0][legal], b[0][legal], rtol=0, atol=1e-5)
        torch.testing.assert_close(a[1], b[1], rtol=0, atol=1e-5)
        assert torch.equal(a[0].argmax(1), b[0].argmax(1))
        tests.append(dict(shifted=shift, max_score_difference=float((a[0][legal]-b[0][legal]).abs().max()),
                          max_gradient_difference=float((a[1]-b[1]).abs().max())))

    def forward(variant):
        def calculate(features, cards, mask):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                base = model(features, cards, mask)
            return variant.apply(base, features, cards, mask).logits
        return calculate

    with torch.no_grad():
        graphs = {key: PolicyGraph(forward(variant), batch) for key, variant in candidates.items()}
        for graph in graphs.values():
            for _ in range(75):
                graph(batch)
        torch.cuda.synchronize()
        times = {key: [] for key in graphs}
        for trial in range(6):
            order = list(graphs) if trial % 2 == 0 else list(reversed(graphs))
            for key in order:
                times[key].append(timed(graphs[key], batch, 175))
    result = dict(iteration=endpoint["iteration"], device=torch.cuda.get_device_name(), tests=tests,
                  graph_ms=times, median_graph_ms={key: median(value) for key, value in times.items()})
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshots", "policy", "endpoint", "output"):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
