import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import taverngym as tg
import torch
from taverngym._core import BcArena, WarbandBank
from taverngym.entity_policy import EntityPolicy

root = Path(__file__).resolve().parent
x = Path(os.environ["X"])
n = x / "night"
b = n / "gardenBuild13"
sys.path.insert(0, str(n))
from bind import check, read, sha
from lobby_course import mask

role = "candidate"
kind = os.environ["GAME_ROLE"]
assert kind in ("standard", "study")
if kind == "study":
    b = Path(os.environ["V"]) / "build"
src = x / "tier" if role == "original" else b / "candidate"
contract = read(root / "contract.json")
p = read(b / (role + ".json"))
assert contract[kind] == p["meta"]["engine"] == tg.build_info()[
    "source_hash"
] and tg.build_is_current(src)
assert sha(Path(tg._core.__file__)) == p["meta"]["native_sha256"]
assert hashlib.sha256(tg.hsrl_config_json().encode()).hexdigest() == p["common"]["rules"]
assert (
    sha(src / "crates/taverngym/data/cards-37.2.json") == p["common"]["cards"] == contract["cards"]
)
assert dict(tg.layout()) == p["common"]["layout"]
L = dict(tg.layout())
shop = 42
assert (
    L["OBS_FLOATS"],
    L["OBS_CARDS"],
    L["N_ACTIONS"],
    L["A_BUY"],
    L["A_PLAY"],
    L["N_POS"],
    L["ITEM_F"],
) == (4707, 130, 335, 8, 46, 8, 55)
lane = int(os.environ["SLURM_PROCID"])
threads = int(os.environ["SLURM_CPUS_PER_TASK"])
torch.set_num_threads(threads)
if lane == 0:
    m, q = check(n / "s2")
    assert (
        m["iteration"] == 44082
        and q["sha256"] == "a325a2eb5d1af17f5bf4969c5deb7e3204221341a611e8342a4f1d5469865790"
    )
    assert any(tg.Game(372213, tg.hsrl_config_json()).legal_mask(0))
    print("PREFLIGHT_OK", kind, contract[kind], flush=True)
bankroot = x / "bound-base/pools"
assert sha(bankroot / "train.jsonl") == contract["train"] != contract["holdout"]
manifest = read(bankroot / "manifest.json")["splits"]


def origins(s):
    assert manifest[s]["sha256"] == contract[s]
    return {u["seed"] >> 1 for t in manifest[s]["turns"].values() for u in t["provenance"]}


left, right = origins("train"), origins("holdout")
assert len(left) == 654 and len(right) == 651 and not left & right
variant = (root / "variant").read_text().strip()
assert variant in ("base", "crest", "bridge")
bank = WarbandBank(str(Path(os.environ["V"]) / "trainB/pool" / (variant + ".jsonl")))
models = []
for i, d in enumerate((x / "train-ready", n / "s2")):
    f = d / "final-policy.pt"
    assert sha(f) == read(d / "endpoint.json")["policy_sha256"] == contract["policy"][i]
    model = EntityPolicy().eval()
    model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True)["model"])
    models.append(model)


def observe(a):
    slots, f, c, m = a.observe()
    ids = np.frombuffer(slots, "<u4").astype(int)
    return (
        ids,
        *[
            np.frombuffer(v, dt).reshape(len(ids), w)
            for v, dt, w in ((f, "<f4", 4707), (c, "<i4", 130), (m, "u1", 335))
        ],
    )


def scores(i, *row):
    return models[i](*[torch.tensor(v) for v in row]).logits.float().numpy()


def digest(*row):
    return hashlib.sha256(b"".join(v.tobytes() for v in row)).hexdigest()


def arena(seeds):
    assert contract["size"] == 10 and contract["opponents"] == 7
    return BcArena.with_warbands(
        seeds,
        True,
        threads,
        bank,
        7,
        1,
        0,
        contract["mode"],
        stop_at_focal_placement=True,
        lobby_masks=[mask(s, 10) for s in seeds],
    )


cards = read(src / "crates/taverngym/data/cards-37.2.json")["cards"]
byid = {d["id"]: d for d in cards}


def tag(d):
    z = byid[d.get("normal") or d["id"]]
    return z.get("official_id") or z["id"]


tags = [None] + [tag(d) for d in cards]
