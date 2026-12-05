"""Replay a development position and measure a single substituted action."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
import taverngym as tg
from taverngym._core import BcArena, WarbandBank
from taverngym.entity_policy import EntityPolicy

from evaluate import runner, verify_runtime
from score import locked_assets, publish, read, sha, tenths


def admit_seed(protocol, seed, split, specs, train, holdout):
    limits = protocol["decision_review"]
    assert limits[f"{split}_seed_start"] <= seed < limits[f"{split}_seed_end"]
    assert seed not in {x["seed"] for x in specs}
    assert str(seed) not in train["anchors"] and str(seed) not in holdout["anchors"]


def observe(arena):
    slots, x, cards, mask = arena.observe()
    if not slots:
        return None
    assert len(slots) == 4
    return x, cards, mask


@torch.inference_mode()
def pick(model, obs, random_draw=None, temperature=1):
    x, cards, mask = obs
    legal = np.flatnonzero(np.frombuffer(mask, "u1"))
    assert len(legal) > 0
    if len(legal) == 1:
        return int(legal[0])
    device = next(model.parameters()).device
    tensors = (np.frombuffer(x, "<f4").reshape(1, tg.OBS_FLOATS),
               np.frombuffer(cards, "<i4").reshape(1, tg.OBS_CARDS),
               np.frombuffer(mask, "u1").reshape(1, tg.N_ACTIONS))
    xs = [torch.from_numpy(t.copy()).to(device) for t in tensors]
    with torch.autocast(device.type, dtype=torch.bfloat16):
        scores = model(*xs).logits.float().cpu().numpy()[0][legal]
    assert np.isfinite(scores).all()
    if random_draw is None:
        return int(legal[scores.argmax()])
    weights = np.exp((scores - scores.max()) / temperature, dtype=np.float64)
    cumulative = np.cumsum(weights)
    return int(legal[min(np.searchsorted(cumulative, random_draw * cumulative[-1], side="right"), len(legal) - 1)])


def state_fingerprint(arena, obs):
    state = arena.state_json(0).encode()
    return dict(state_sha256=sha256(state).hexdigest(),
                observation_sha256=sha256(b"".join(obs)).hexdigest())


def capture(new_arena, model, seed, split, step, turn, alternative, identity):
    arena, prefix = new_arena(seed), []
    for i in range(16000):
        obs = observe(arena)
        if obs is None:
            break
        original = pick(model, obs)
        snapshot = json.loads(arena.state_json(0))
        legal = list(map(int, np.flatnonzero(np.frombuffer(obs[2], "u1"))))
        exact_step = step is not None and step == i
        legal_alternative_on_turn = turn is not None and turn == snapshot["turn"] and alternative in legal and alternative != original
        if exact_step or legal_alternative_on_turn:
            assert alternative in legal and alternative != original
            player = snapshot["players"][seed % 8]
            return dict(identity=identity, seed=seed, split=split, seat=seed % 8,
                        lobby=snapshot["lobby_races"], turn=snapshot["turn"], step=i, prefix=prefix,
                        original=original, alternative=alternative,
                        original_name=tg.action_name(original), alternative_name=tg.action_name(alternative),
                        legal=[{"id": j, "name": tg.action_name(j)} for j in legal],
                        context={k: player[k] for k in ("gold", "free_refreshes", "tier", "health", "armor",
                                                         "hero", "shop", "hand", "board")},
                        **state_fingerprint(arena, obs))
        prefix.append(original)
        arena.step([original])
    raise ValueError("No matching development state with both legal, different actions")


def outcome(new_arena, model, case, first, draws=None, temperature=1):
    arena = new_arena(case["seed"])
    assert len(case["prefix"]) == case["step"]
    for action in case["prefix"]:
        obs = observe(arena)
        assert obs and 0 <= action < tg.N_ACTIONS and obs[2][action]
        arena.step([action])
    obs = observe(arena)
    assert obs and state_fingerprint(arena, obs) == {
        k: case[k] for k in ("state_sha256", "observation_sha256")
    }
    assert pick(model, obs) == case["original"] and obs[2][case["alternative"]]
    arena.step([first])
    for i in range(16000):
        obs = observe(arena)
        if obs is None:
            row, = json.loads(arena.results())  # rejects guards, truncation and non-natural ranks
            assert row["seed"] == case["seed"] and row["seat"] == case["seat"] and row["lobby"] == case["lobby"]
            donor = {f["seat"]: f["donor"] for f in row["warband"]["installed"] if f["turn"] == 1}
            assert len(donor) == 7 and len(set(donor.values())) == 7
            return dict(rank=row["rank"], decisions=row["decisions"], donors=donor,
                        max_turn=max(rd["turn"] for rd in row["rounds"]))
        arena.step([pick(model, obs, draws[i] if draws is not None else None, temperature)])
    raise RuntimeError("Decision review exceeded its action guard")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("protocol", type=Path)
    ap.add_argument("arena", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("checkpoint_sha256")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cmd = ap.add_subparsers(dest="command", required=True)
    rec = cmd.add_parser("capture")
    rec.add_argument("seed", type=int)
    rec.add_argument("alternative", type=int)
    rec.add_argument("out", type=Path)
    when = rec.add_mutually_exclusive_group(required=True)
    when.add_argument("--step", type=int)
    when.add_argument("--turn", type=int)
    rec.add_argument("--split", choices=("discovery", "validation"), default="discovery")
    trial = cmd.add_parser("compare")
    trial.add_argument("case", type=Path)
    trial.add_argument("out", type=Path)
    trial.add_argument("--rollouts", type=int, default=1)
    trial.add_argument("--temperature", type=float)
    trial.add_argument("--rng-seed", type=int, default=1880)
    a = ap.parse_args()
    protocol = read(a.protocol)
    e, field = protocol["evaluation"], protocol["arena"]
    verify_runtime(a.arena, field)
    if a.device == "cuda":
        assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name().startswith("NVIDIA H100 NVL")
    assert sha(a.checkpoint) == a.checkpoint_sha256
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    specs, train, holdout = locked_assets(a.arena, protocol)
    assert sha(train["bank"]) == train["sha256"]
    if a.device == "cuda":
        model, _ = runner(a.arena).load_model(str(a.checkpoint.resolve()))
    else:
        checkpoint = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        model = EntityPolicy(**checkpoint["meta"]["model"]).eval()
        model.load_state_dict(checkpoint["model"], strict=True)
    bank = WarbandBank(train["bank"])
    identity = dict(engine=field["engine"], checkpoint=a.checkpoint_sha256, arena=train["sha256"],
                    protocol=sha(a.protocol), precision=e["precision"], device=a.device,
                    policy_batch_size=e["policy_batch_size"] if a.device == "cuda" else 1)

    def new_arena(seed):
        return BcArena.with_warbands([seed], True, 1, bank, 7, 1, 0, field["mode"])

    if a.command == "capture":
        admit_seed(protocol, a.seed, a.split, specs, train, holdout)
        assert 0 <= a.alternative < tg.N_ACTIONS
        publish(a.out, capture(new_arena, model, a.seed, a.split, a.step, a.turn, a.alternative, identity))
        return
    case = read(a.case)
    assert case["identity"] == identity
    admit_seed(protocol, case["seed"], case["split"], specs, train, holdout)
    assert 1 <= a.rollouts <= 128 and (a.temperature is None or np.isfinite(a.temperature) and a.temperature > 0)
    assert a.rollouts == 1 or a.temperature is not None
    rng = np.random.default_rng(a.rng_seed)
    pairs = []
    for _ in range(a.rollouts):
        draws = rng.random(16000) if a.temperature is not None else None
        before = outcome(new_arena, model, case, case["original"], draws, a.temperature)
        after = outcome(new_arena, model, case, case["alternative"], draws, a.temperature)
        assert before["donors"] == after["donors"]
        delta = tenths(protocol, after["rank"]) - tenths(protocol, before["rank"])
        pairs.append(dict(original=before, suggested=after, delta_tenths=delta))
    if a.temperature is None:
        assert outcome(new_arena, model, case, case["original"]) == pairs[0]["original"]
    result = dict(identity=identity, state_sha256=case["state_sha256"], case_sha256=sha(a.case),
                  turn=case["turn"], step=case["step"], original=case["original_name"],
                  suggested=case["alternative_name"], temperature=a.temperature,
                  continuation_rng_seed=a.rng_seed, pairs=pairs,
                  delta_hsrl_score=sum(p["delta_tenths"] for p in pairs) / (10 * len(pairs)),
                  evidence_unit="one development or validation game state")
    publish(a.out, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
