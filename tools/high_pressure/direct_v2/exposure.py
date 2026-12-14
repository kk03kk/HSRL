"""Greedy natural starts used only to measure training-bank exposure."""

import json
import os
from collections import Counter

import numpy as np
import torch
from common import (
    arena,
    check,
    contract,
    lane,
    mask,
    models,
    n,
    observe,
    read,
    root,
    scores,
    variant,
    x,
)

assert int(os.environ["SLURM_NTASKS"]) == 8
pilot = (root / "stage").read_text().strip() == "pilot"
ref = read(n / "sLift14/release.json")
pa, pol = check(n / "sKit14")
assert (
    pa["iteration"] == 45063
    and all(ref[k] == v for k, v in pa.items())
    and all(ref["policy"][k] == v for k, v in pol.items())
)
assert pol["sha256"] == "d29160ac0f2f78455c15383997f4ca38a5fd50186ecdba316c4aec78107e7789"
selected = n / "sKit14"
endpoint = read(selected / "endpoint.json")
models[1].load_state_dict(
    torch.load(selected / "final-policy.pt", map_location="cpu", weights_only=True)["model"]
)
assert contract["study"] == "6f6f0c7fbe9ea8aa"
seeds = []
halls = Counter()
for s in range(6683722147000000000, 6683722147000060000):
    h = mask(s, 10)
    if halls[h] >= 2:
        continue
    halls[h] += 1
    seeds.append(s)
    if len(seeds) == 504:
        break
assert len(seeds) == len(set(seeds)) == 504 and set(halls.values()) == {2}
if lane == 0:
    for f in [
        n / "unseen.json",
        x / "bound-base/fresh.json",
        *n.glob("*/paired.json"),
        *n.glob("*Eval*/seeds.json"),
        n / "threeStage14/seeds.json",
    ]:
        assert not set(seeds).intersection(read(f))
    for f in [n / "sLift14/panel.json", n / "sKit14/panel.json", n / "liftPool14b/dev.json"]:
        assert not set(seeds).intersection(r["seed"] for r in read(f))
if pilot:
    seeds = list(range(6593722141000000000, 6593722141000000128))
planned = seeds[lane::8]

assert variant == "bridge" and not pilot
with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
    a = arena(planned)
    for t in range(1600):
        ids, f, c, m = observe(a)
        if not len(ids):
            break
        act = scores(1, f, c, m).argmax(1)
        assert m[np.arange(len(ids)), act].all()
        a.step(act.tolist())
    else:
        raise ValueError("guard")
    records = json.loads(a.results())
    assert [z["seed"] for z in records] == planned
    assert all(
        z["lobby"] == mask(z["seed"], 10)
        and z["seat"] == z["seed"] % 8
        and z["rank"] in range(1, 9)
        for z in records
    )
    with (root / f"exposed-{lane}.json").open("x") as stream:
        json.dump(records, stream)
    print("OK", lane, len(records), flush=True)
