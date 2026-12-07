"""Read back a completed 13030 campaign panel without loading weights or submitting jobs."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from math import isclose
from pathlib import Path

from compare_v3_segments import difference


def read(path):
    return json.loads(path.read_bytes())


def placements(folder, seeds, expected, shard_size):
    rows = []
    for start in range(0, len(seeds), shard_size):
        path = folder / f"candidate-{start // shard_size}.json.gz"
        with gzip.open(path, "rt", encoding="utf8") as stream:
            shard = json.load(stream)
        if any(shard.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Wrong evaluation inputs in {path}")
        for row, seed in zip(shard["rows"], seeds[start:start + shard_size], strict=True):
            seat, lobby, rank = row["seat"], row["lobby"], row["rank"]
            if (row["seed"] != seed or seat != seed % 8 or not 0 < lobby < 1024 or lobby.bit_count() != 5
                    or type(rank) is not int or not 1 <= rank <= 8):
                raise ValueError(f"Invalid placement for seed {seed} in {path}")
            rows.append((seed, seat, lobby, rank))
    return rows


def check(work, registration, stage):
    campaign = read(registration)
    manifest = (work / "campaign.sha256").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != campaign["campaign_manifest_sha256"]:
        raise ValueError("Campaign manifest differs from registration")
    digests = {name: digest for digest, name in (line.split(maxsplit=1) for line in manifest.decode().splitlines())}
    contract_name = "panel/deploy/37.2-v3.0.json"
    raw_contract = (work / contract_name).read_bytes()
    if hashlib.sha256(raw_contract).hexdigest() != digests[contract_name]:
        raise ValueError("Evaluation contract differs from the sealed campaign")
    contract = json.loads(raw_contract)
    evaluation = campaign["evaluation"]
    seed_file = work / "panel/seeds.json"
    seed_hash = hashlib.sha256(seed_file.read_bytes()).hexdigest()
    seeds = read(seed_file)
    if (seed_hash != evaluation["panel_seeds_sha256"] or seed_hash != contract["evaluation"]["seeds_sha256"]
            or len(set(seeds)) != len(seeds) or len(seeds) != evaluation["games_each"]):
        raise ValueError("Seed panel differs from registration")
    weights = campaign["recipe"]["placement_utility"]
    if (weights != contract["evaluation"]["score_weights"]
            or evaluation["bank_sha256"] != contract["arena"]["holdout_bank_sha256"]):
        raise ValueError("Score or holdout bank differs from registration")
    common = dict(engine=contract["arena"]["engine"], bank=evaluation["bank_sha256"],
                  precision=contract["evaluation"]["inference"], seed_manifest=seed_hash)
    endpoint_bytes = (work / stage / "endpoint.json").read_bytes()
    result_bytes = (work / stage / "paired-results.json").read_bytes()
    archived = campaign.get("completed_segments", {}).get(stage)
    if archived and (hashlib.sha256(endpoint_bytes).hexdigest() != archived["endpoint_sha256"]
                     or hashlib.sha256(result_bytes).hexdigest() != archived["paired_sha256"]):
        raise ValueError("Completed receipts differ from registration")
    endpoint = json.loads(endpoint_bytes)
    receipt = json.loads(result_bytes)
    if endpoint["iteration"] != receipt["iteration"]:
        raise ValueError("Scored iteration differs from the completed endpoint")
    panels = []
    for label, policy in [("baseline", campaign["parent_policy_sha256"]), (stage, endpoint["policy_sha256"])]:
        panels.append(placements(work / "panel" / label, seeds, dict(common, policy_sha256=policy),
                                 contract["evaluation"]["shard_size"]))
    if any(left[:3] != right[:3] for left, right in zip(*panels, strict=True)):
        raise ValueError("The two policies faced different seeds, seats or lobbies")
    output = {}
    for group in ("all", "mech", "no_mech"):
        left, right = [[r for r in rows if group == "all" or bool(r[2] & 16) == (group == "mech")]
                       for rows in panels]
        paired = difference(left, right, weights)
        recorded = receipt["panel"][group]["paired"]
        for a, b in zip([paired["delta"], *paired["ci95"]], [recorded["delta"], *recorded["ci95"]], strict=True):
            if not isclose(a, b, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Score or paired interval differs for {group}")
        counts = []
        for rows in (left, right):
            ranks = Counter(r[3] for r in rows)
            counts.append([ranks[i] for i in range(1, 9)])
        output[group] = dict(n=len(left), **paired, baseline_places=counts[0], candidate_places=counts[1])
    return dict(iteration=endpoint["iteration"], policy_sha256=endpoint["policy_sha256"], panel=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="Frozen campaign directory or local copy of its panel and receipts")
    parser.add_argument("stage", choices=("seg1", "seg2", "seg3"))
    parser.add_argument("--registration", type=Path, default=Path(__file__).resolve().parents[2]
                        / "deploy/37.2-v3-13030-nine-hour.json")
    args = parser.parse_args()
    print(json.dumps(check(args.work, args.registration, args.stage), indent=2))
