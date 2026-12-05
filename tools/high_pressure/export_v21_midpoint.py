"""Export the tested V2.1 midpoint as a research inference bundle with parent hashes."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import taverngym as tg
from taverngym.ppo_train import inputs, make_model, model_output

from audit_v21_decisions import load_policy, midpoint, read


@torch.inference_mode()
def export(args):
    args.output.mkdir(parents=True, exist_ok=False)
    plan = read(args.campaign / "v21.json")
    assert tg.build_info()["source_hash"] == plan["arena"]["engine"] and tg.build_is_current("source")
    segments = args.segments or [args.campaign / f"stage-{i:02}" for i in (2, 3)]
    parent = []
    for segment in segments:
        endpoint = read(segment / "endpoint.json")
        assert endpoint["config"]["source"] == plan["arena"]["engine"]
        parent.append(dict(iteration=endpoint["iteration"], policy=str(segment / "final-policy.pt"),
                           policy_sha256=endpoint["policy_sha256"]))
    assert read(segments[1] / "endpoint.json")["from_iteration"] == parent[0]["iteration"]
    policy = midpoint(*(load_policy(ref) for ref in parent))
    variant = "V2.1-midpoint-" + "-".join(str(ref["iteration"]) for ref in parent)
    metadata = dict(schema="main-model-only", variant=variant, weights=[0.5, 0.5],
                    parents=[{k: r[k] for k in ("iteration", "policy_sha256")} for r in parent])
    output = args.output / (variant + ".pt")
    torch.save(dict(iteration=parent[-1]["iteration"], model={k: v.cpu() for k, v in policy.state_dict().items()},
                    meta=dict(source=plan["arena"]["engine"]), policy=metadata), output)
    restored = make_model(torch.load(output, weights_only=True, map_location="cpu")["model"], 256)
    assert all(torch.equal(t, restored.state_dict()[k]) for k, t in policy.state_dict().items())
    batch = []
    with gzip.open(args.states, "rt") as source:
        for line in source:
            snapshot = json.loads(line)
            game = tg.Game.from_json(json.dumps(snapshot["state"]))
            seat = snapshot["seat"]
            f, c = game.observe(seat)
            batch.append((np.frombuffer(f, "<f4"), np.frombuffer(c, "<i4"), np.frombuffer(game.legal_mask(seat), "u1")))
            if len(batch) == 64:
                break
    assert len(batch) == 64
    f, c, m = map(np.stack, zip(*batch, strict=True))
    batch_args = inputs(f, c, m)
    expected = model_output(policy, *batch_args, "bf16").logits
    assert torch.equal(expected, model_output(restored, *batch_args, "bf16").logits)
    torch.set_num_threads(4)
    cpu = restored.cpu()
    cf, cc, cm = (torch.from_numpy(x) for x in (f, c, m))
    logits = cpu(cf, cc, cm).logits
    greedy = logits.argmax(1).numpy()
    assert m[np.arange(len(m)), greedy].all()
    np.savez_compressed(args.output / "cpu-parity.npz", features=f, cards=c, mask=m, actions=greedy,
                        legal_scores=logits.masked_fill(~cm.bool(), 0).numpy())
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(**metadata, engine=plan["arena"]["engine"], policy_sha256=digest, parity_states=len(m),
                  tensors=len(policy.state_dict()), approved_for_promotion=False)
    (args.output / "receipt.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("campaign", "states", "output"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--segments", type=Path, nargs=2, metavar=("PARENT", "CHILD"))
    export(cli.parse_args())
