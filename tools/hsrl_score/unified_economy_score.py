"""Aggregate the preregistered equal-seed confirmation of the two sealed policies."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random


REWARDS = (10, 5, 0, -1, -2, -4, -7, -10)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_arm(directory, name, specs):
    rows, decisions, errors, observed = [], Counter(), Counter(), Counter()
    receipts = []
    for index in range(4):
        receipt = read(directory / f"receipt-{index}.json")
        path = directory / f"{name}-{index}.json.gz"
        assert sha(path) == receipt["results"][name]["rows"]
        receipts.append(receipt)
        with gzip.open(path, "rt", encoding="utf8") as stream:
            data = json.load(stream)
        rows.extend(data["rows"])
        decisions.update(data["decisions"])
        errors.update(data["resource_errors"])
        observed.update(data["events"])
    for expect, row in zip(specs, rows, strict=True):
        assert all(row[k] == v for k,v in expect.items())
        assert row["rank"] in range(1,9)
    ranks = Counter(row["rank"] for row in rows)
    n = len(rows)
    return rows, dict(score=sum(REWARDS[k-1]*n for k,n in ranks.items())/(10*n),
              rank_counts=sorted(ranks.items()), mean_rank=sum(k*v for k,v in ranks.items())/n,
              wins=ranks[1], top2=ranks[1]+ranks[2], top4=sum(ranks[k] for k in range(1,5)),
              bottom2=ranks[7]+ranks[8], eighth=ranks[8], resource_errors=errors,
              tested_events=observed, decision_effect=decisions,
              hardware=sorted({r["hardware"] for r in receipts}))


def interval(groups):
    """Resample complete paired lobby groups and normalize by sampled game count."""
    rng = random.Random(202612043680)
    samples = []
    for i in range(12000):
        group = rng.choices(groups, k=len(groups))
        samples.append(sum(s for s, _ in group)/(10*sum(n for _,n in group)))
    samples.sort()
    return [samples[round((len(samples)-1)*p)] for p in (.025,.975)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    root=args.directory.parent
    lock=read(root/"confirmation-lock.json")
    seed_file=root/"confirmation-seeds.json"
    assert sha(seed_file)==lock["seeds"]
    specs=read(seed_file)
    assert len(specs)==1000
    for k in range(4):
        shard=read(args.directory/f"receipt-{k}.json")
        assert shard["phase"]=="confirm" and shard["candidate"]==lock["policy"]
        assert shard["seed_manifest"]==lock["seeds"] and shard["bank"]==lock["bank"]
    base, old=load_arm(args.directory,"baseline",specs)
    revised,new=load_arm(args.directory,"unified",specs)
    grouped=defaultdict(list)
    for left,right in zip(base,revised,strict=True):
        assert left["lobby"]==right["lobby"]
        grouped[left["lobby"]].append(REWARDS[right["rank"]-1]-REWARDS[left["rank"]-1])
    data=dict(policy=lock["policy"],seed_manifest=lock["seeds"],lobbies=len(grouped),games=len(specs),
              baseline=old,unified=new,paired_delta=round(new["score"]-old["score"],6),
              paired_interval_95=interval([(sum(g),len(g)) for g in grouped.values()]))
    (args.directory/"paired-summary.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(json.dumps(data,indent=2),flush=True)


if __name__=="__main__":
    main()
