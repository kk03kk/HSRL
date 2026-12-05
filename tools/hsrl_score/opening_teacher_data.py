"""Mine natural T1 recruit states for an isolated opening-head distillation."""

import argparse
from collections import Counter
import gzip
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import taverngym as tg
from taverngym._core import BcArena, WarbandBank
from taverngym.ppo_train import make_model
import torch

from unified_economy import load_head


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name()
    assert tg.build_info()["source_hash"] == "12fa9cbb4e90ee40"
    main = json.loads(args.endpoint.read_bytes())
    with args.policy.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == main["policy_sha256"]
    with args.bank.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == main["config"]["branch"]["arena_plan"]["seven"]["bank_sha256"]
    bundled = torch.load(args.policy, map_location="cpu", weights_only=True)
    model = make_model(bundled["model"], 256)
    guide = load_head(model, bundled["policy"])
    bank = WarbandBank(str(args.bank))
    cases = Counter()
    temporary = args.output.with_suffix(".partial")
    assert not args.output.exists()
    with gzip.open(temporary, "wt", encoding="utf8", compresslevel=2) as out:
        for start in range(args.start, args.start + args.games, 256):
            seeds = range(start, min(start+256,args.start+args.games))
            arena = BcArena.with_warbands(list(seeds), True, 8, bank, 7, 1, 0, "board-replay-t1")
            seen = set()
            for _ in range(12):
                slots, f, c, m = arena.observe()
                slots = np.frombuffer(slots, dtype="<u4")
                assert len(slots), len(seen)
                x = np.frombuffer(f, dtype="<f4").reshape(len(slots), tg.OBS_FLOATS)
                cards = np.frombuffer(c, dtype="<i4").reshape(len(slots), tg.OBS_CARDS)
                mask = np.frombuffer(m, dtype="u1").reshape(len(slots), tg.N_ACTIONS)
                shop = cards[:, model.groups["shop"][1]]
                hand = cards[:, model.groups["hand"][1]]
                board = cards[:, model.groups["board"][1]]
                buys = mask[:, guide.buy.cpu().numpy()].astype(bool)
                had_apple = ((shop == guide.ids["apple"]) & buys).any(1)
                had_crew = ((shop == guide.ids["crew"]) & buys).any(1)
                for row, index in enumerate(slots):
                    index = int(index)
                    if index in seen or round(float(x[row, 0])*20) < 1:
                        continue
                    state = json.loads(arena.state_json(index))
                    if state["phase"] != "Recruit":
                        continue
                    seen.add(index)
                    seed = seeds[index]
                    cases["observed"] += 1
                    if state["turn"] != 1 or x[row, 7] != np.float32(.3) or board[row].any() or hand[row].any():
                        continue
                    if had_apple[row] and had_crew[row]:
                        label = "apple_crew"
                    elif had_apple[row] and seed % 5 == 0:
                        label = "apple_without_crew"
                    elif seed % 61 == 0:
                        label = "ordinary"
                    else:
                        continue
                    cases[label] += 1
                    out.write(json.dumps(dict(seed=seed, seat=seed%8, split=args.split,label=label,state=state),
                                         separators=(",",":"))+"\n")
                if len(seen) == len(seeds):
                    break
                batch = tuple(torch.from_numpy(buf.copy()).cuda() for buf in (x, cards, mask))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = guide.apply(model(*batch), *batch).logits
                picks = logits.argmax(1).cpu().numpy()
                assert mask[np.arange(len(slots)), picks].all()
                arena.step(picks.tolist())
            assert len(seen) == len(seeds), (start,len(seen))
    temporary.replace(args.output)
    report = dict(source_iteration=bundled["iteration"], policy=main["policy_sha256"],
                  split=args.split, start=args.start,games=args.games,counts=cases)
    args.output.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("policy","endpoint","bank","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--start",type=int,required=True)
    cli.add_argument("--games",type=int,required=True)
    cli.add_argument("--split",choices=("fit","dev"),required=True)
    main(cli.parse_args())
