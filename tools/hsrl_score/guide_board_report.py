"""Summarize archived boards or one V3.0 evaluation with the project guide routes."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

from guide_routes import BY_KEY, NAMES, TECH, classify_board, units
from teaching_report import canonical_catalog


def read(path):
    return json.loads(path.read_bytes())


def raw_panel(folder, name, contract, expected_policy):
    field, spec = contract["arena"], contract["evaluation"]
    seed_file = Path(spec["seeds"])
    assert hashlib.sha256(seed_file.read_bytes()).hexdigest() == spec["seeds_sha256"]
    seeds = read(seed_file)
    assert len(seeds) == len(set(seeds)) == 3000
    for i in range(100):
        with gzip.open(folder / f"candidate-{i}.json.gz", "rt") as f:
            shard = json.load(f)
        assert (shard["policy_sha256"],shard["engine"],shard["bank"],shard["precision"],shard["seed_manifest"]) == (
            expected_policy,field["engine"],field["holdout_bank_sha256"],spec["inference"],spec["seeds_sha256"])
        for s, r in zip(seeds[i*30:(i+1)*30], shard["rows"], strict=True):
            assert s == r["seed"] and r["seat"] == s % 8 and 1 <= r["rank"] <= 8
            t = r["terminal"]
            b = [[m["card"] & 65535, m["atk"], m["hp"], m["races"], m["kw"] | m["bonus_kw"], m["shield_hits"]]
                 for m in t["board"]]
            frame = r["rounds"][-1] if r["rounds"] else {}
            yield ["current", name, s, r["rank"], r["lobby"], frame.get("turn",0),frame.get("tier",0),
                   t["agrees_with_last_end"], b]


def archive_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        yield from map(json.loads, f)


def stat(key, rank, store):
    record = store.setdefault(key, [0, 0, 0, 0, 0])
    for i, value in enumerate((1, rank == 1, rank <= 4, rank >= 7, rank)):
        record[i] += value


def summarize(rows, cards, destination):
    base = canonical_catalog(cards)
    catalog = [(base[c["id"]],bool(c["normal"])) for c in cards]
    stats, seen = {}, defaultdict(set)
    ledger = destination / "boards.tsv.gz"
    destination.mkdir(parents=True, exist_ok=True)
    with gzip.open(ledger, "wt", encoding="utf-8", newline="") as f:
        table = csv.writer(f, delimiter="\t")
        table.writerow(("panel","model","seed","rank","lobby","turn","tier","old","primary","evidence",
                        "overlap","tech_shell","board"))
        for panel, name, seed, rank, lobby, turn, tier, ok, board in rows:
            key = (panel, name)
            if seed in seen[key]:
                raise ValueError((key, seed))
            seen[key].add(seed)
            result = stats.setdefault(panel, {}).setdefault(name, {})
            b = units(board, catalog)
            tags = classify_board(b, ok)
            new = tags["primary"]
            old = "mismatch" if not ok else next(iter(tags["strict"]), "unknown")
            family = BY_KEY[new].family if new in BY_KEY else new
            if new == "hybrid":
                families = {BY_KEY[k].family for k in tags["leaders"]}
                if len(families) == 1:
                    family = next(iter(families))
            for group in ("all", "mech" if lobby & 16 else "no_mech"):
                g = result.setdefault(group, {})
                for tablekey, val in (("routes",new),("strict",old),("family",family),("evidence",tags["level"])):
                    stat(val,rank,g.setdefault(tablekey,{}))
                for val in tags["routes"]:
                    stat(val,rank,g.setdefault("inclusive",{}))
                if old == "unknown":
                    stat(new,rank,g.setdefault("recovered",{}))
                if tags["tech"]:
                    stat(new,rank,g.setdefault("tech_overlays",{}))
            table.writerow((panel,name,seed,rank,lobby,turn,tier,old,new,tags["level"],",".join(tags["routes"]),
                            int(tags["tech"])," | ".join(f"{'金' if m.golden else ''}{m.name} {raw[1]}/{raw[2]}" for m,raw in zip(b,board,strict=True))))
    (destination / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, separators=(",",":")),encoding="utf-8")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--boards",type=Path)
    source.add_argument("--panel",type=Path,help="Directory containing candidate-0.json.gz through candidate-99.json.gz")
    parser.add_argument("--contract",type=Path)
    parser.add_argument("--policy-sha256")
    parser.add_argument("--label")
    parser.add_argument("--cards",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.panel and not all((args.label,args.policy_sha256,args.contract)):
        parser.error("--panel requires --label, --policy-sha256 and --contract")
    rows = archive_rows(args.boards) if args.boards else raw_panel(args.panel,args.label,read(args.contract),args.policy_sha256)
    summarize(rows, read(args.cards)["cards"],args.output)
