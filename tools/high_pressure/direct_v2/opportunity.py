import json
import os
import re
import sys
from collections import Counter

import numpy as np
import torch
from common import *

sys.path.insert(0, str(root))
from final_comp_report import INVALID, classify, december_guides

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
guides = december_guides(src / "crates/taverngym/data/cards-37.2.json")
from evaluate_v3 import terminal_board
from lobby_course import OPTIONS

assert len(OPTIONS[10]) == 252 and L["A_UPGRADE"] == 3 and contract["study"] == "6f6f0c7fbe9ea8aa"
seeds = []
halls = Counter()
for s in range(6683722141000000000, 6683722141000060000):
    h = mask(s, 10)
    if halls[h] >= 8:
        continue
    halls[h] += 1
    seeds.append(s)
    if len(seeds) == 2016:
        break
assert len(seeds) == len(set(seeds)) == 2016 and set(halls.values()) == {8}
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


def run(ss, mode):
    a = arena(ss)
    records = [
        {
            "seed": s,
            "mode": mode,
            "lobby": mask(s, 10),
            "actions": [],
            "at": {},
            "buys": 0,
            "forced": [],
        }
        for s in ss
    ]
    for t in range(1600):
        ids, f, c, m = observe(a)
        if not len(ids):
            break
        pred = scores(1, f, c, m)
        act = pred.argmax(1)
        for j, k in enumerate(ids):
            r = records[k]
            turn = round(f[j, 0] * 20)
            q = int(act[j])
            tier = round(f[j, 10] * 6)
            if turn in (6, 8) and m[j, 0] and turn not in r["at"]:
                hp = round(f[j, 5] * 40 + f[j, 6] * 20)
                rem = round(f[j, 7] * 10) - round(f[j, 11] * 10)
                hammer = any(
                    byid[cards[w - 1]["normal"] or cards[w - 1]["id"]]["name_zh"] == "硬锤英雄"
                    for w in c[j, 19:42]
                    if w
                )
                r["at"][turn] = [
                    t,
                    tier,
                    hp,
                    rem,
                    hammer,
                    bool(m[j, 3]),
                    q,
                    digest(f[j], c[j], m[j]),
                ]
                if turn == 8 and tier == 4 and m[j, 3]:
                    if mode == 1:
                        q = 3
                    elif mode == 0:
                        v = pred[j].copy()
                        v[3] = -np.inf
                        q = int(v.argmax())
                    if q != int(act[j]):
                        act[j] = q
                        r["forced"].append(t)
            if 8 <= turn <= 10 and 8 <= q < 16:
                w = c[j, 42 + q - 8]
                if w and cards[w - 1]["kind"] == "minion" and cards[w - 1]["tier"] >= 5:
                    r["buys"] += 1
            r["actions"].append(q)
        assert m[np.arange(len(ids)), act].all()
        a.step(act.tolist())
    else:
        raise RuntimeError("guard")
    for j, (r, z) in enumerate(zip(records, json.loads(a.results()), strict=True)):
        assert (
            z["seed"] == r["seed"]
            and z["lobby"] == r["lobby"]
            and z["seat"] == r["seed"] % 8
            and z["rank"] in range(1, 9)
        )
        term = terminal_board(a, j, z)
        board = []
        for u in term["board"]:
            v = cards[u["card"] & 65535]
            board.append(
                [
                    byid[v["normal"] or v["id"]]["name_zh"],
                    bool(v["normal"]),
                    u["atk"],
                    u["hp"],
                    u["races"],
                ]
            )
        label = classify(board, guides)[0] if term["agrees_with_last_end"] else INVALID
        r["dmg"] = sum(
            e["damage"]
            for e in z["warband"]["focal_combats"]
            if 8 <= e["turn"] <= 10 and e["outcome"] == "loss"
        )
        r["t12"] = any(rnd["turn"] == 12 for rnd in z["rounds"])
        r["t14"] = any(rnd["turn"] == 14 for rnd in z["rounds"])
        r.update(
            rank=z["rank"],
            board=board,
            comp=label,
            grade=(classify(board, guides)[1] or {}).get("grade", 0) if label != INVALID else 0,
            up=next((u["turn"] for u in z["rounds"] if u["tier"] >= 5), 99),
            six=any(u["tier"] >= 6 for u in z["rounds"]),
        )
    return records


cuts = []
arms = []
with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
    for mode in (0, 1):
        ss = planned.copy()
        for i in range(5):
            try:
                out = run(ss, mode)
                break
            except RuntimeError as failure:
                z = re.search(
                    r"seed ([0-9]+) seat [0-9]+ turn [0-9]+: invalid terminal game; turn_limit=false combat_truncations=1 recruit_truncations=0",
                    str(failure),
                )
                if not z:
                    raise
                bad = int(z[1])
                assert bad in ss
                ss.remove(bad)
                cuts.append(bad)
        else:
            raise ValueError("guard")
        arms.append(out)
        print("PACE", lane, mode, len(out), sum(bool(r["forced"]) for r in out), flush=True)
with (root / f"pace-{lane}.json").open("x") as f:
    json.dump(
        {"planned": planned, "arms": arms, "cuts": cuts, "policy": pol["sha256"]},
        f,
        ensure_ascii=False,
    )
