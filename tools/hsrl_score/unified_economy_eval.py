"""Evaluate a sealed economy policy, and audit real actions on the paired games."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import taverngym as tg
from taverngym._core import BcArena, WarbandBank
from taverngym.ppo_train import make_model
import torch

from unified_economy import SUPPORTED_SCHEMAS, load_head
from unified_economy_data import (
    ACTIONS, CARD_INDEX, CARDS, CATALOG, END, NAMES, REFRESH, RE_BUY, RE_PLAY, TEN,
    apply, cid, game, naturally_dominated, obs, player, rows_at,
)

REWARDS = (10, 5, 0, -1, -2, -4, -7, -10)
ENGINE = "12fa9cbb4e90ee40"
PARENT = "683c522ef826db1d6ba307d76e05742c2559a8b37a31cd017f68a35a32f7cbfb"


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    partial.replace(path)


class Policies:
    def __init__(self, project, candidate, cpu=False):
        import_path = project / "artifacts/audits/37.2-autonomous-20261204/phase-c"
        sys.path.insert(1, str(import_path))
        from armor_adapter import ArmorAdapter
        from economic_coach import Coach, apply_guidance

        self.data = project / "artifacts/audits/37.2-v14-hsrl-score-from3278-20261204"
        parent = self.data / "final-policy.pt"
        assert sha(parent) == PARENT
        source = torch.load(parent, map_location="cpu", weights_only=True)
        self.device = "cpu" if cpu else "cuda"
        self.hardware = torch.cuda.get_device_name() if not cpu else "CPU comparison"
        if cpu:
            from taverngym.entity_policy import EntityPolicy
            self.base = EntityPolicy().eval()
            self.base.load_state_dict(source["model"], strict=True)
        else:
            self.base = make_model(source["model"], 256)
        self.old = Coach(ArmorAdapter(self.base)).to(self.device).eval()
        policy = source["policy"]
        assert source["iteration"] == 3680 and (policy["floor_weight"], policy["pair_weight"]) == (1.0, 0.85)
        self.old.net.load_state_dict(policy["coach"], strict=True)
        self.old.parent.net.load_state_dict(policy["armor"], strict=True)
        self.apply_old = apply_guidance
        novel = torch.load(candidate, map_location="cpu", weights_only=True)
        assert novel["policy"]["schema"] in SUPPORTED_SCHEMAS and novel["policy"]["parent_policy_sha256"] == PARENT
        assert novel["iteration"] == source["iteration"]
        assert novel["model"].keys() == source["model"].keys()
        assert all(torch.equal(weight, novel["model"][k]) for k, weight in source["model"].items())
        self.new = load_head(self.base, novel["policy"])

    @torch.inference_mode()
    def infer(self, observation):
        inputs = tuple(torch.from_numpy(np.ascontiguousarray(x)).to(self.device) for x in observation)
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            raw = self.base(*inputs)
            old = self.apply_old(self.old, raw, *inputs, 1.0, 0.85)
            new = self.new.apply(raw, *inputs)
        assert torch.equal(raw.value, new.value) and torch.equal(raw.placement_logits, new.placement_logits)
        raw, old, new = (v.logits.float().cpu().numpy() for v in (raw, old, new))
        return raw, old, new


def card_slots(c, pol):
    return {int(i): (int(c[pol.base.groups[zone][1]][j]) - 1)
            for zone, actions in (("hand", pol.old.play), ("shop", pol.old.buy))
            for j, i in enumerate(actions)}


def ordinary(state, seat):
    p = state["players"][seat]
    return dict(gold=p["gold"], armor=p["armor"], stock=p["free_refreshes"],
                hand=[CATALOG[cid(z)]["id"] for z in p["hand"] if cid(z) >= 0],
                frozen=any(z.get("frozen") for z in p["shop"]),
                next_gold=p.get("gold_next_turn"), bodies=len(p["board"]),
                battlecries=p["stats"].get("battlecries_triggered"))


def chain(pol, snapshot, seat, variant):
    applicant = game(snapshot)
    result = []
    while applicant.turn == snapshot["turn"] and len(result) < 102:
        observation = obs(applicant, seat)
        scores = pol.infer(tuple(x[None] for x in observation))
        legal = observation[-1].astype(bool)
        legal_actions = np.where(legal)[0]
        action = int(legal_actions[scores[variant][0, legal].argmax()])
        cards = card_slots(observation[1], pol)
        played = RE_PLAY.fullmatch(NAMES[action])
        if played:
            cards[action] = int(observation[1][pol.base.groups["hand"][1]][int(played.group(1))]) - 1
        before = ordinary(json.loads(applicant.state_json()), seat)
        result.append(dict(action=NAMES[action], card=CATALOG.get(cards.get(action), {}).get("id"),
                           score=float(scores[variant][0, action]), **before))
        if action == END:
            break
        apply(applicant, seat, action)
    return result


def known_cases(pol, project, output):
    source = project / "artifacts/audits/37.2-v14-3680-decision-audit-20261204"
    specs = {(int(row["seed"]), row["turn"], row["decision_number_zero_based"]): row["id"]
             for row in read(source / "ten-cases.json")["cases"]}
    results = {}
    for row, _ in rows_at(source, 4):
        key = (int(row["seed"]), row["turn"], row["step"])
        if key not in specs:
            continue
        snap, seat = row["state"], row["seat"]
        x, c, m = obs(game(snap), seat)
        raw, old, new = pol.infer((x[None], c[None], m[None]))
        raw, old, new = raw[0], old[0], new[0]
        explanation, = pol.new.explain(*(torch.from_numpy(v[None]).to(pol.device) for v in (x, c, m, raw)))
        results[specs[key]] = dict(seed=key[0], turn=key[1], step=key[2],
            initial=ordinary(snap, seat), incumbent=chain(pol, snap, seat, 1), candidate=chain(pol, snap, seat, 2),
            scores=[dict(action=NAMES[i], old=float(old[i]), new=float(new[i]),
                         raw=float(raw[i]), learned_offset=float(new[i]-raw[i])) for i in np.flatnonzero(m)],
            explanation=explanation)
    assert len(results) == len(TEN), sorted(results)
    write(output / "ten-replay.json", results)


def capture_arm(pol, bank_path, specs, variant, output, audit):
    seeds = [s["seed"] for s in specs]
    seats = [s["seat"] for s in specs]
    arena = BcArena.with_warbands(seeds, True, 8, WarbandBank(str(bank_path)), 7, 1, 0, "board-replay-t1")
    traces = defaultdict(list)
    active_states = defaultdict(list)
    counters = Counter()
    # Get the irregular position-0 spell and shop groups once.
    by_play = dict(zip(pol.old.play, range(len(pol.old.play)), strict=True))
    by_buy = dict(zip(pol.old.buy, range(len(pol.old.buy)), strict=True))
    hand_slice, shop_slice = (pol.base.groups[s][1] for s in ("hand", "shop"))
    watch_spells = {CARDS[k] for k in ("armor", "apple", "coin", "brann")}
    while True:
        slots, features, cards, masks = arena.observe()
        slots = np.frombuffer(slots, dtype="<u4")
        count = len(slots)
        if not count:
            break
        f = np.frombuffer(features, dtype="<f4").reshape(count, tg.OBS_FLOATS)
        c = np.frombuffer(cards, dtype="<i4").reshape(count, tg.OBS_CARDS)
        m = np.frombuffer(masks, dtype="u1").reshape(count, tg.N_ACTIONS)
        take = m.argmax(1)
        keep = np.flatnonzero(m.sum(1) > 1)
        if len(keep):
            raw, old, new = pol.infer((f[keep], c[keep], m[keep]))
            actual = (old, new)[variant - 1]
            old_pick, new_pick = old.argmax(1), new.argmax(1)
            take[keep] = actual.argmax(1)
            valid = m[keep].astype(bool)
            assert np.isfinite(new[valid]).all()
            changes = np.any((old != new) & valid, axis=1)
            flip = old_pick != new_pick
            counters.update(decisions=len(keep), any_logit_changed=int(changes.sum()), greedy_changed=int(flip.sum()))
            for i in np.flatnonzero(flip):
                if audit:
                    counters[f"flip:{NAMES[old_pick[i]].split('(')[0].split(' {')[0]}->{NAMES[new_pick[i]].split('(')[0].split(' {')[0]}"] += 1
        counters["forced"] += count - len(keep)
        if audit:
            turns = np.rint(20*f[:, 0]).astype(int)
            money = np.rint(10*f[:, 7]).astype(int)
            arm = np.rint(20*f[:, 6]).astype(int)
            stock = np.rint(3*f[:, 14]).astype(int)
            for i, slot in enumerate(slots):
                k = int(slot)
                action = int(take[i])
                position = by_play.get(action)
                buy_position = by_buy.get(action)
                identifier = -1
                if position is not None:
                    identifier = int(c[i, hand_slice][position]) - 1
                if buy_position is not None:
                    identifier = int(c[i, shop_slice][buy_position]) - 1
                entry = dict(turn=int(turns[i]), action=NAMES[action],
                             card=CATALOG.get(identifier, {}).get("id"), frozen=bool(f[i,15]),
                             gold=int(money[i]), armor=int(arm[i]), free=int(stock[i]))
                idx = len(traces[k])
                traces[k].append(entry)
                if (
                    (identifier in watch_spells and position is not None)
                    or (identifier == CARDS["armor"] and buy_position is not None and (arm[i] >= 5 or turns[i] < 6))
                    or (action == REFRESH and stock[i] > 0 and money[i] == 0 and turns[i] <= 5)
                ):
                    active_states[k].append((idx, json.loads(arena.state_json(k))))
        assert m[np.arange(count), take].all()
        arena.step(take.tolist())
    rows = json.loads(arena.results())
    for expected, row in zip(specs, rows, strict=True):
        assert all(row[k] == v for k, v in expected.items()), (expected, row["seed"])
        assert 1 <= row["rank"] <= 8
    errors, events = [], Counter()
    if audit:
        for k, flags in active_states.items():
            for idx, state in flags:
                start = traces[k][idx]
                remainder = []
                for entry in traces[k][idx:]:
                    if entry["turn"] != start["turn"]:
                        break
                    remainder.append(entry)
                    if entry["action"] == "EndTurn":
                        break
                act = ACTIONS[start["action"]]
                card = CARD_INDEX.get(start["card"], -1)
                event = start["card"] or "Refresh"
                events[event] += 1
                if state["phase"] != "Recruit" or state["players"][seats[k]]["pending"]:
                    continue
                row = dict(seed=seeds[k], turn=start["turn"], step=idx, seat=seats[k],
                           state=state, act=start["action"])
                verdict = naturally_dominated(row, remainder, game(state), state["players"][seats[k]], act, card)
                if verdict:
                    why, better = verdict
                    errors.append(dict(seed=seeds[k], turn=start["turn"], step=idx, category=why,
                                       error=start["action"], alternative=NAMES[better], route=remainder,
                                       before=ordinary(state,seats[k])))
        with gzip.open(output.with_name(output.stem + "-mistakes.json.gz"), "wt", encoding="utf8") as stream:
            json.dump(errors, stream, ensure_ascii=False)
    receipt = dict(engine=ENGINE, bank=sha(bank_path), mode="greedy", decisions=dict(counters),
                   events=dict(events), resource_errors=dict(Counter(x["category"] for x in errors)),
                   score_tenths=sum(REWARDS[r["rank"] - 1] for r in rows), rows=rows)
    with gzip.open(output, "wt", encoding="utf8", compresslevel=3) as stream:
        json.dump(receipt, stream)
    print(output.name,len(rows), receipt["score_tenths"] / (10 * len(rows)), receipt["resource_errors"], flush=True)
    return receipt


def verify_draws(project, runtime, name, receipt):
    sys.path.insert(1, str(runtime))
    from evaluate_global_curve import verify_curve
    manifest = read(runtime / "pools/manifest.json")
    split = manifest["splits"][name]
    sources = {(int(t), rec["seed"]): rec for t, stage in split["turns"].items() for rec in stage["provenance"]}
    assert not {rec["seed"] for rec in receipt["rows"]} & {key[1] for key in sources}
    return dict(verify_curve(receipt["rows"], sources, manifest["ranges"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("runtime", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("phase", choices=("cases", "dev", "confirm"))
    cli.add_argument("--cpu", action="store_true", help="Standalone case diagnosis in FP32")
    cli.add_argument("--index", type=int, default=0)
    args = cli.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert tg.build_info()["source_hash"] == ENGINE
    assert tg.build_is_current(str(args.runtime / "source"))
    if args.cpu:
        assert args.phase == "cases"
    else:
        assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name()
    pol = Policies(args.project,args.candidate,args.cpu)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.phase == "cases":
        known_cases(pol,args.project,args.output)
        return
    frozen = read(args.runtime / "pools/manifest.json")
    if args.phase == "dev":
        split = "train"
        start = 3722587485003000000 + args.index * 512
        specs = [dict(seed=i, seat=i%8) for i in range(start, start + 192)]
        expected = None
    else:
        split = "holdout"
        expected = sha(args.output.parent / "confirmation-seeds.json")
        ledger = read(args.output.parent / "confirmation-seeds.json")
        assert len(ledger) == len({row["seed"] for row in ledger}) == 1000
        specs = ledger[args.index*250:(args.index+1)*250]
        assert len(specs) == 250
        seal = read(args.output.parent / "confirmation-lock.json")
        assert (seal["seeds"],seal["policy"]) == (expected, sha(args.candidate))
    bank = args.runtime / "pools" / (split + ".jsonl")
    assert sha(bank) == frozen["splits"][split]["sha256"]
    results = {}
    for variant, arm in enumerate(("baseline", "unified"), start=1):
        path = args.output / f"{arm}-{args.index}.json.gz"
        receipt = capture_arm(pol,bank,specs,variant,path,True)
        results[arm] = dict(rows=sha(path), draw_checks=verify_draws(args.project,args.runtime,split,receipt),
                            score=receipt["score_tenths"] / (10 * len(specs)), decisions=receipt["decisions"],
                            resource_errors=receipt["resource_errors"])
    write(args.output / f"receipt-{args.index}.json", dict(candidate=sha(args.candidate), baseline=PARENT,
            seed_manifest=expected, engine=ENGINE, hardware=pol.hardware, bank=sha(bank), phase=args.phase, results=results))


if __name__ == "__main__":
    main()
