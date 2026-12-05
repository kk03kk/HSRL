"""No-update check of the frozen HSRL PPO sampler versus the sealed inference bundle."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from unified_economy import load_head


def main(project, candidate, output):
    audits = project / "artifacts/audits"
    phase = audits / "37.2-autonomous-20261204/phase-c"
    night = audits / "37.2-firestone-night-20261203"
    sys.path[1:1] = [str(phase), str(audits / "37.2-firestone-v5-20261203")]
    from anchored_checkpoint import load_policy
    from ppo_firestone_night import frozen_trainer
    from score import read, sha
    from train import FocalFields

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    trainer = frozen_trainer(night/"ppo_train.frozen.py", read(night/"37.2-firestone-night.json"),
        read(audits/"37.2-reward-mainline-20261202/mean/inheritance.json"))
    trainer.UTILITY = (1.0,0.5,0.0,-0.1,-0.2,-0.4,-0.7,-1.0)
    payload = torch.load(candidate,map_location="cpu",weights_only=True)
    base = trainer.make_model(payload["model"],256)
    base_state = {k:v.detach().cpu().clone() for k,v in base.state_dict().items()}
    embedded = load_head(base,payload["policy"])
    assert all(not p.requires_grad for p in embedded.parameters())
    packaged, (version, _) = load_policy(candidate,trainer)
    assert version == 3680
    raw = trainer.model_output
    def train_forward(model, features, cards, mask, precision):
        return embedded.apply(raw(model,features,cards,mask,precision),features,cards,mask)
    trainer.model_output = train_forward
    script_run = audits/"37.2-v14-hsrl-score-from3278-20261204"
    fields = FocalFields(script_run/"train-arena.json")
    first = 3722587485009000100
    rng = torch.Generator(device="cuda").manual_seed(2026120420)
    batch, stats = trainer.sample(base,first,32,32,8,"bf16",output/"parity-failure.json",
            ("seven",),arena_factory=fields,temperature=2.0,generator=rng)
    index = np.arange(len(batch["actions"]))
    options = dict(microbatch=512,precision="bf16",temperature=2.0)
    on_policy = trainer.policy_kl(base,batch,index,**options)
    trainer.model_output = raw
    sealed = trainer.policy_kl(packaged,batch,index,**options)
    bare = trainer.policy_kl(base,batch,index,**options)
    assert stats["terminal_events"] == 32
    assert on_policy["log_ratio_rms"] < 1e-5 and sealed["log_ratio_rms"] < 1e-5
    assert bare["log_ratio_rms"] > sealed["log_ratio_rms"] * 10
    assert all(torch.equal(base_state[k],v.detach().cpu()) for k,v in base.state_dict().items())
    result = dict(policy_sha256=sha(candidate),hardware=torch.cuda.get_device_name(),seed_start=first,
           games=32,decisions=len(index),optimizer_updates=0,sampler=on_policy,sealed=sealed,head_disabled=bare)
    (output/"ppo-parity.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("project","candidate","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    main(args.project,args.candidate,args.output)
