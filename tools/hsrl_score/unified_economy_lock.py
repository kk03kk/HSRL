"""Hash and freeze a candidate before the fresh V1.4 confirmation starts."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def development_gate(candidate):
    target = candidate.parent
    review = json.loads((target/"ten-replay.json").read_bytes())
    routes = {key: row["candidate"] for key, row in review.items()}
    last = {key: route[-1] for key,route in routes.items()}
    assert all(step["action"]=="EndTurn" for step in last.values())
    assert not any(step["card"]=="BG28_500" for step in routes["01"])
    assert "BG28_500" in last["02"]["hand"]
    assert last["03"]["stock"]==2
    assert "BG28_810" in last["04"]["hand"]
    assert "BG28_966" in last["05"]["hand"] and "BG28_966" in last["07"]["hand"]
    for idx, step in enumerate(routes["06"]):
        if step["card"]=="BG28_966" and step["action"].startswith("Play"):
            assert last["06"]["frozen"]
            assert not any(s["action"]=="Refresh" for s in routes["06"][idx+1:])
    assert "BGS_Treasures_030" in last["08"]["hand"] and last["08"]["next_gold"]==2
    assert "BG28_810" in last["09"]["hand"] and last["09"]["stock"]==1
    assert any(step["card"]=="PRE15_136260" and step["action"].startswith("Play") for step in routes["10"])
    assert last["10"]["bodies"]>review["10"]["initial"]["bodies"]
    controls = json.loads((target/"positive-controls.json").read_bytes())["sample"]
    assert controls["refresh_trigger"]["chosen_action_changed"]==0
    assert controls["brann_followed_by_battlecry"]["chosen_action_changed"]==0
    dev_path = target.parent/"dev/receipt-0.json"
    arms = json.loads(dev_path.read_bytes())["results"]
    assert sum(arms["unified"]["resource_errors"].values()) <= sum(arms["baseline"]["resource_errors"].values()) / 2
    assert arms["unified"]["score"] >= arms["baseline"]["score"] - 0.03
    return dev_path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("run", "candidate", "runtime"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    path=args.run
    target=path/"confirmation-lock.json"
    candidate=args.candidate
    fit=json.loads((candidate.parent/"fit.json").read_bytes())
    parity=json.loads((candidate.parent/"ppo-parity.json").read_bytes())
    assert digest(candidate)==fit["sha256"]==parity["policy_sha256"]
    assert parity["sampler"]["log_ratio_rms"]<1e-5 and parity["sealed"]["log_ratio_rms"]<1e-5
    dev = development_gate(candidate)
    value=dict(policy=digest(candidate),seeds=digest(path/"confirmation-seeds.json"),
        bank=digest(args.runtime/"pools/holdout.jsonl"),engine="12fa9cbb4e90ee40",
        checkpoint=3680,baseline=fit["incumbent_sha256"],
        wheel=json.loads((args.runtime/"wheel.json").read_bytes())["sha256"],dev=digest(dev),
        manifest=digest(args.runtime/"pools/manifest.json"))
    # The independently hashed pool manifest is the source of the holdout asset identity.
    manifest=json.loads((args.runtime/"pools/manifest.json").read_bytes())
    assert manifest["splits"]["holdout"]["sha256"]==value["bank"]
    with target.open("x",encoding="utf8") as out:
        json.dump(value,out,indent=2)
        out.write("\n")


if __name__=="__main__":
    main()
