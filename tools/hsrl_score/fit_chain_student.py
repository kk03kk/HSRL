"""Train a disposable core-policy student on verified natural recruit chains."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from taverngym.ppo_train import make_model

from audit_chain_cases import END, by_entity, context, strict_gain, step
from unified_economy import load_head
from unified_economy_data import game, NAMES, obs


def play_pair(row):
    return all(NAMES[row[route][0]].startswith(("Play ", "Magnetize ")) for route in ("bad", "good"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        yield from map(json.loads, stream)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def forward(model, head, batch):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        raw = model(*batch)
        full = head.apply(raw, *batch)
    return raw.logits.float(), full.logits


def batch_for(data):
    return tuple(torch.from_numpy(np.stack(field)).cuda() for field in zip(*data, strict=True))


def observations(records, limit=2):
    cases, bad, good, weights = [], [], [], []
    for row in records:
        state = row["state"]
        seat = row["seat"]
        sim = game(state)
        for index, action in enumerate(row["good"][:limit]):
            x = obs(sim, seat)
            if x[2].sum() <= 1:
                break
            assert x[2][action]
            cases.append(x)
            bad.append(row["bad"][0] if index == 0 else action)
            good.append(action)
            weights.append(0.72 if index == 0 else 0.25)
            sim.step(seat, action)
    return cases, torch.tensor(bad, device="cuda"), torch.tensor(good, device="cuda"), torch.tensor(weights, device="cuda")


def swap_hand_slots(row):
    """Keep a hand-order variant only when replay proves the same gain."""
    seat, state = row["seat"], row["state"]
    first = context(state, seat, row["bad"][0])
    second = context(state, seat, row["good"][0])
    if not first or not second or first[0] != "hand" or second[0] != "hand" or first[2] == second[2]:
        return None
    modified = deepcopy(state)
    hand = modified["players"][seat]["hand"]
    i, j = (next(index for index, card in enumerate(hand) if card["hid"] == ref[2]) for ref in (first, second))
    hand[i], hand[j] = hand[j], hand[i]
    mapped, finals = {}, {}
    for name in ("bad", "good"):
        original, trial = game(state), game(modified)
        current, changed = state, modified
        mapped[name] = []
        for index, action in enumerate(row[name]):
            chosen = action
            if index < 2:
                reference = context(current, seat, action)
                if reference is None:
                    return None
                chosen = by_entity(changed, seat, reference)
                if chosen is None:
                    return None
                current = step(original, seat, action)
            changed = step(trial, seat, chosen)
            if changed is None:
                return None
            mapped[name].append(chosen)
        finals[name] = changed
    expected = {int(eid): delta for eid, delta in row["gain"].items()}
    if strict_gain(finals["bad"], finals["good"], seat) != expected:
        return None
    return dict(row, **mapped, state=modified)


@torch.inference_mode()
def teacher_probs(parent, head, states):
    result = []
    for start in range(0, len(states), 128):
        a, b = forward(parent, head, batch_for(states[start:start + 128]))
        result.append(torch.stack([(a / 2).softmax(1), (b / 2).softmax(1)]))
    return torch.cat(result, dim=1)


@torch.inference_mode()
def assess(model, head, cases):
    counts = Counter()
    prepared = []
    for row in cases:
        seat = row["seat"]
        observed = game(row["state"])
        for action in row["bad"]:
            actual = step(observed, seat, action)
            assert actual is not None
        comparison = game(row["state"])
        for action in row["good"]:
            optimum = step(comparison, seat, action)
            assert optimum is not None
        assert strict_gain(actual, optimum, seat)
        prepared.append((row, actual, optimum, game(row["state"]), []))
    counts["cases"] = len(prepared)
    active = prepared
    for _ in range(101):
        if not active:
            break
        actions = []
        for start in range(0, len(active), 128):
            segment = active[start:start+128]
            inputs = [obs(engine, record["seat"]) for record, _, _, engine, _ in segment]
            _, logits = forward(model, head, batch_for(inputs))
            actions.extend(logits.argmax(1).tolist())
        remaining = []
        for action, (row, actual, optimum, trial, sequence) in zip(actions, active, strict=True):
            seat = row["seat"]
            if action == END:
                state = json.loads(trial.state_json())
                improved = sequence == row["good"] or state == optimum or bool(strict_gain(actual, state, seat))
                counts["verified_chain_or_same_outcome"] += improved
                counts["unchanged_error_chain"] += sequence == row["bad"]
                counts["different_other_outcome"] += sequence != row["bad"] and not improved
            else:
                assert trial.legal_mask(seat)[action]
                trial.step(seat, action)
                sequence.append(action)
                remaining.append((row, actual, optimum, trial, sequence))
        active = remaining
    if active:
        counts["did_not_complete_turn"] = len(active)
    return dict(counts)


def main(args):
    torch.manual_seed(37204084)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(37204084)
    home = args.research
    output = args.output
    output.mkdir(exist_ok=False, parents=True)
    split = defaultdict(list)
    indices = sorted(int(path.name.split("-")[1].split(".")[0]) for path in home.glob("findings-*.jsonl.gz"))
    assert indices == list(range(len(indices))) and 0 < args.fit_shards < len(indices)
    for index in indices:
        path = home / f"findings-{index}.jsonl.gz"
        name = "fit" if index < args.fit_shards else "dev"
        split[name].extend(row for row in rows(path) if row["verified"] and row["bad"][0] != row["good"][0])
    counts = {name: dict(cases=len(found), games=len({row["seed"] for row in found})) for name, found in split.items()}
    if len({row["seed"] for row in split["fit"]}) < 8 or len({row["seed"] for row in split["dev"]}) < 5:
        result = dict(decision="insufficient-natural-verified-cases", counts=counts)
        (output / "fit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
        print(result, flush=True)
        return
    assert {r["seed"] for r in split["fit"]}.isdisjoint(r["seed"] for r in split["dev"])
    bundle = torch.load(args.policy, map_location="cpu", weights_only=True)
    endpoint = json.loads(args.endpoint.read_bytes())
    assert endpoint["policy_sha256"] == digest(args.policy) and bundle["iteration"] == endpoint["iteration"]
    policy = bundle["policy"]
    parent = make_model(bundle["model"], 128)
    head = load_head(parent, policy)
    student = make_model(bundle["model"], 128)
    trainable = (("pointers.play.", "pointers.magnetize.", "pair_context.play.", "pair_context.magnetize.")
                 if args.play_pairs_only else
                 ("scalar_actions.", "pointers.", "pair_context.", "encoder.layers.7.", "encoder.norm."))
    for name, parameter in student.named_parameters():
        parameter.requires_grad_(name.startswith(trainable))
    siblings = []
    training_cases = [row for row in split["fit"] if not args.play_pairs_only or play_pair(row)]
    assert training_cases
    if args.protected:
        siblings = [trial for row in training_cases if (trial := swap_hand_slots(row)) is not None]
    train, bad, good, weights = observations(training_cases + siblings)
    anchor = []
    teaching_turns = {(row["seed"], row["turn"]) for row in split["fit"]}
    anchor_probability = min(.22, 0.66 / args.fit_shards)
    for index in range(args.fit_shards):
        path = home / f"guided-snapshots-{index}.jsonl.gz"
        for row in rows(path):
            if (row["seed"], row["turn"]) not in teaching_turns and rng.random() < anchor_probability:
                candidate = obs(game(row["state"]), row["seat"])
                if candidate[2].sum() > 1:
                    anchor.append(candidate)
    assert len(anchor) >= 128
    reference = teacher_probs(parent, head, train)
    normal = teacher_probs(parent, head, anchor)
    protected_train, protected_dev = [], []
    if args.protected:
        for index in indices:
            path = args.protected / f"findings-{index}.jsonl.gz"
            target = protected_train if index < args.fit_shards else protected_dev
            target.extend(row for row in rows(path) if row["verified"] and row["bad"][0] != row["good"][0])
        assert protected_train and protected_dev
        assert {item["seed"] for item in protected_train}.isdisjoint(item["seed"] for item in protected_dev)
        protection, control_bad, control_good, _ = observations(protected_train, 4 if args.protect_follow_through else 2)
        protected_reference = teacher_probs(parent, head, protection)
    reference = reference.clone()
    arange = torch.arange(len(train), device="cuda")
    for arm in reference:
        transfer = torch.where(bad != good, weights * arm[arange, bad], weights * (1 - arm[arange, good]))
        arm *= torch.where(bad == good, 1 - weights, 1).unsqueeze(1)
        same = bad == good
        arm[arange[same], good[same]] += weights[same]
        distinct = ~same
        arm[arange[distinct], bad[distinct]] -= transfer[distinct]
        arm[arange[distinct], good[distinct]] += transfer[distinct]
    optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=4e-6, weight_decay=0)
    for iteration in range(args.steps):
        selected = rng.integers(len(train), size=24)
        preserve_count = 48 if protected_train else 72
        preserved = rng.integers(len(anchor), size=preserve_count)
        training_batch = [train[i] for i in selected] + [anchor[i] for i in preserved]
        distributions = [reference[:, selected], normal[:, preserved]]
        if protected_train:
            n_controls = 40 if args.protect_follow_through else 24
            protected = rng.integers(len(protection), size=n_controls)
            training_batch.extend(protection[i] for i in protected)
            distributions.append(protected_reference[:, protected])
        batch = batch_for(training_batch)
        target = torch.cat(distributions, dim=1)
        logits = torch.stack(forward(student, head, batch))
        legal = batch[2].bool().unsqueeze(0)
        # Invalid actions are -inf in the policy. A soft target puts zero mass
        # there, so use a finite floor before forming the cross-entropy product.
        logits = logits.masked_fill(~legal, -1e9)
        loss_per = -(target * F.log_softmax(logits / 2, dim=-1)).sum(-1)
        loss = loss_per[:, :24].mean() + 2 * loss_per[:, 24:].mean()
        if args.play_pairs_only and protected_train:
            # Keep both the known good action and the feasible competing action
            # in the objective. Only controls that supplied a real choice count.
            indices = torch.arange(len(protected), device="cuda")
            a, b = control_good[protected], control_bad[protected]
            guided = logits[-1, -len(protected):]
            target_margin = (protected_reference[-1, protected, a].clamp_min(1e-20).log()
                             - protected_reference[-1, protected, b].clamp_min(1e-20).log()) * 2
            floor = target_margin.clamp(0, 2)
            margin_loss = F.relu(floor - guided[indices, a] + guided[indices, b]) * (a != b)
            loss = loss + margin_loss.mean()
        if args.protect_follow_through:
            a = control_good[protected]
            reference_probs = protected_reference[-1, protected]
            expected = reference_probs.argmax(1) == a
            target_p = reference_probs.gather(1, a[:, None]).squeeze(1)
            competitor_p = reference_probs.scatter(1, a[:, None], 0).amax(1)
            gap = 2 * (target_p.clamp_min(1e-20).log() - competitor_p.clamp_min(1e-20).log())
            floor = gap.clamp(0, 2)
            guided = logits[-1, -len(protected):]
            target_score = guided.gather(1, a[:, None]).squeeze(1)
            competing_score = guided.scatter(1, a[:, None], -1e9).amax(1)
            loss = loss + 3 * (F.relu(floor - target_score + competing_score) * expected).mean()
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()
        if iteration in (0, args.steps - 1):
            print("student", iteration + 1, float(loss.detach()), flush=True)
    path = output / "student.pt"
    torch.save(dict(bundle, model={k: v.detach().cpu() for k, v in student.state_dict().items()}), path)
    baseline, candidate = (assess(model, head, split["dev"]) for model in (parent, student))
    decision = "needs-natural-game-validation"
    if (candidate.get("unchanged_error_chain", 0) > baseline.get("unchanged_error_chain", 0) / 2
            or candidate.get("verified_chain_or_same_outcome", 0) <= baseline.get("verified_chain_or_same_outcome", 0)
            or candidate.get("did_not_complete_turn", 0)):
        decision = "held-out-chain-gate-failed"
    controls = {}
    if protected_dev:
        controls = {name: assess(model, head, protected_dev)
                    for name, model in (("baseline", parent), ("candidate", student))}
        before, after = (controls[name].get("verified_chain_or_same_outcome", 0)
                         for name in ("baseline", "candidate"))
        if before - after > max(1, round(.05 * before)):
            decision = "known-correct-chain-regression"
    seal = dict(iteration=bundle["iteration"], policy_sha256=digest(path), baseline_sha256=endpoint["policy_sha256"],
                decision=decision, counts=counts, baseline=baseline, candidate=candidate,
                protected_controls=controls,
                anchor_examples=len(anchor), verified_hand_order_siblings=len(siblings), steps=args.steps,
                play_pairs_only=args.play_pairs_only, protect_follow_through=args.protect_follow_through,
                train_cases_used=len(training_cases))
    (output / "fit.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf8")
    print(json.dumps(seal), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("policy", "endpoint", "research", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--steps", type=int, default=140)
    parser.add_argument("--fit-shards", type=int, default=3)
    parser.add_argument("--play-pairs-only", action="store_true")
    parser.add_argument("--protected", type=Path)
    parser.add_argument("--protect-follow-through", action="store_true")
    args = parser.parse_args()
    if args.protect_follow_through and not args.protected:
        parser.error("--protect-follow-through requires --protected replay cases")
    main(args)
