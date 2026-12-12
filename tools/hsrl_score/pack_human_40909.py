"""Repack the December P60 experiment from frozen NUS calibration artifacts."""

import argparse
import gzip
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import taverngym as tg

AUDITS = Path(os.environ["HSRL_AUDITS"]).resolve()
FID_DIR = AUDITS / "37.2.2-combat-fidelity"
sys.path.insert(0, str(FID_DIR))
from bank_lib_v2 import CARDS, RICH_KEYS, load_targets, scale_rich_record

PARSED_T4_14 = FID_DIR / "parsed_t4_14_rich.jsonl.gz"
PARSED_T1_3 = FID_DIR / "parsed_t1_3_rich.jsonl.gz"
SPLIT_MAP_PATH = FID_DIR / "origin_split_v2.json"
CARD_TABLE_REF = AUDITS / "37.2.2-lv2-bank/pools/train.jsonl"


def lines(path):
    with gzip.open(path, "rt", encoding="utf8") as source:
        yield from source


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scale_record(rec, factor, t, seed):
    assert rec["family"] == "ordinary"
    fr = rec["frame"]
    if abs(factor - 1.0) > 1e-6:
        fr = scale_rich_record(fr, factor)
    row = {"turn": t, "seed": seed, "tier": int(fr["tier"]), "board": fr["board"]}
    for k in RICH_KEYS:
        v = fr.get(k)
        if v is not None and v != [] and v != {}:
            row[k] = v
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--base-t4-7-dir", type=Path, default=AUDITS / "37.2.2-lv3-bank-v2")
    args = ap.parse_args()

    bank_dir = args.bank_dir.resolve()
    name, targets = load_targets(bank_dir)

    assert (tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS) == (4127, 130, 335)
    assert tg.server_rules_version() == "37.2.2-hsrl"
    patch_str = tg.server_rules_version()
    with CARD_TABLE_REF.open() as header_file:
        card_table = int(json.loads(header_file.readline())["card_table"])

    split_map = json.loads(SPLIT_MAP_PATH.read_text())
    parsed_t4_14 = [json.loads(l) for l in lines(PARSED_T4_14)]
    by_t_p = {t: [r for r in parsed_t4_14 if r["turn"] == t] for t in range(4, 15)}

    base_pools = defaultdict(list)

    # 1. T1-T3 raw clean rich human boards (1.0x clean normalization)
    for line in lines(PARSED_T1_3):
        r = json.loads(line)
        fr = scale_rich_record(r, 1.0)
        base_pools[(r["split"], int(r["turn"]))].append(
            {
                "family": "ordinary",
                "origin": r["origin"],
                "label": r["label"],
                "frame": fr,
            }
        )

    # 2. T4-T14 calibrated rich ordinary human boards
    for t in range(4, 15):
        cal_root = (args.base_t4_7_dir if (t <= 7) else bank_dir) / "calibrated"
        c_t = [json.loads(l) for l in lines(cal_root / f"cal-T{t}.jsonl.gz")]
        assert len(c_t) == len(by_t_p[t]), (t, len(c_t), len(by_t_p[t]))
        for pr, cr in zip(by_t_p[t], c_t):
            assert pr["origin"] == cr["origin"], (t, pr["origin"], cr["origin"])
            if cr["status"] != "accepted":
                continue
            sp = split_map[cr["origin"]]
            base_pools[(sp, t)].append(
                {
                    "family": "ordinary",
                    "origin": cr["origin"],
                    "label": cr["label"],
                    "frame": cr["frame"],
                }
            )

    for t in range(15, 19):
        for line in lines(bank_dir / "t15_18" / f"hq-T{t}.jsonl.gz"):
            x = json.loads(line)
            if x["status"] == "accepted":
                assert split_map[x["origin"]] == x["split"]
                base_pools[x["split"], t].append(
                    {
                        "family": "ordinary",
                        "origin": x["origin"],
                        "label": x["label"],
                        "frame": x["frame"],
                    }
                )

    human = {m["card"] for r in parsed_t4_14 for m in r["board"]}
    human.update(m["card"] for l in lines(PARSED_T1_3) for m in json.loads(l)["board"])
    for t in range(8, 19):
        frames = [r["frame"] for sp in ("train", "holdout") for r in base_pools[sp, t]]

        def kw(m):
            return m["kw"] | m.get("bonus_kw", 0)

        def summary(frames):
            bs = [r["board"] for r in frames]

            def rate(fn):
                return round(sum(fn(b) for b in bs) / len(bs), 3)

            return {
                "n": len(bs),
                "shield": rate(lambda b: any(kw(m) & 2 for m in b)),
                "reborn": rate(lambda b: any(kw(m) & 8 for m in b)),
                "multi": rate(lambda b: sum(bool(kw(m) & 10) for m in b) >= 2),
                "dr": rate(lambda b: any("DEATHRATTLE" in CARDS[m["card"]]["keywords"] for m in b)),
                "beast": rate(
                    lambda b: sum(bool(m["races"] & 1) and m["races"] != 2047 for m in b) >= 3
                ),
                "undead": rate(
                    lambda b: sum(bool(m["races"] & 256) and m["races"] != 2047 for m in b) >= 3
                ),
            }

        print(t, summary(frames), summary(by_t_p[t]) if t <= 14 else "", flush=True)
    for k, group in base_pools.items():
        assert len(group) >= 8
        assert all(m["card"] in human for r in group for m in r["frame"]["board"])
    pools_dir = bank_dir / "pools"
    pools_dir.mkdir(exist_ok=False)
    split_rows = {"train": [], "holdout": []}
    turn_powers = defaultdict(list)
    origins_by_split = {"train": set(), "holdout": set()}
    turns_meta = {"train": {}, "holdout": {}}
    rich_cov = {"train": Counter(), "holdout": Counter()}

    for sp in ("train", "holdout"):
        sp_off = 10_000_000 if sp == "train" else 20_000_000
        for t in range(1, 101):
            src_t = min(t, 18)
            tgt = targets[t]
            fac = (tgt / targets[18]) if t > 18 else 1.0
            src_list = base_pools[(sp, src_t)]
            fam_cnt = Counter(r["family"] for r in src_list)
            prov = []
            for ix, r in enumerate(src_list):
                seed = sp_off + 10000 * t + ix + 1
                row = scale_record(r, fac, t, seed)
                ref_p = row.get("reference_power") or sum(m["atk"] + m["hp"] for m in row["board"])
                turn_powers[t].append(ref_p)
                split_rows[sp].append(row)
                if "origin" in r:
                    origins_by_split[sp].add(r["origin"])
                if t <= 18:
                    for k in RICH_KEYS:
                        if k in row:
                            rich_cov[sp][k] += 1
                prov.append(
                    {"seed": seed, "tier": int(row["tier"]), "power": ref_p, "family": r["family"]}
                )
            turns_meta[sp][str(t)] = {
                "n": len(src_list),
                "ordinary": fam_cnt["ordinary"],
                "beast": fam_cnt["beast"],
                "undead": fam_cnt["undead"],
                "target": tgt,
                "provenance": prov,
            }

    ranges = [[1, max(targets[t], max(turn_powers[t]))] for t in range(1, 101)]
    header = {
        "schema": 5,
        "patch": patch_str,
        "card_table": card_table,
        "ranges": ranges,
        "finale_rank_lock": False,
    }
    manifest = {
        "name": name,
        "targets": targets,
        "origin_overlap": len(origins_by_split["train"] & origins_by_split["holdout"]),
        "train_origins": len(origins_by_split["train"]),
        "holdout_origins": len(origins_by_split["holdout"]),
        "ranges": ranges,
        "rich_t1_18_coverage": {sp: dict(rich_cov[sp]) for sp in ("train", "holdout")},
        "splits": {},
    }

    for sp in ("train", "holdout"):
        p = pools_dir / f"{sp}.jsonl"
        with p.open("w", encoding="utf8") as f:
            f.write(json.dumps(header, separators=(",", ":")) + "\n")
            for row in split_rows[sp]:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        manifest["splits"][sp] = {
            "sha256": sha256_file(p),
            "rows": len(split_rows[sp]),
            "turns": turns_meta[sp],
        }
        print(
            f"[{name}] Wrote {sp}.jsonl: rows={len(split_rows[sp])} sha256={manifest['splits'][sp]['sha256'][:16]}",
            flush=True,
        )

    assert manifest["origin_overlap"] == 0, f"Origin leakage! {manifest['origin_overlap']}"

    (pools_dir / "manifest.json").write_text(json.dumps(manifest))
    print("SPLIT_OK", manifest["train_origins"], manifest["holdout_origins"])


if __name__ == "__main__":
    main()
