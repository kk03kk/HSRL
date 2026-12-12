"""Re-evaluate a real client's decision trace without opening or controlling the game."""
import argparse
from collections import Counter
from dataclasses import replace
import gzip
import json
from pathlib import Path, PureWindowsPath
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "desktop"), str(PROJECT / "tools/live_replay")]

from live_session import LiveLog
from release_deployment import OfficialDeployment, ReleasePolicy, digest, read
from legacy_client.live.actions import bind_actions
from legacy_client.live.action_profiles import PROFILES
from legacy_client.live.adaptive import AdaptiveProjector, direct_target_choice, prospective_target
from legacy_client.live.contracts import Binding
from legacy_client.live.logs import LogReader
from legacy_client.live.policy import DesktopPolicy
from legacy_client.live.practical import PracticalGeometry


def decisions(folder):
    with gzip.open(folder / "decisions-full.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["event"] == "decision":
                yield row


def raw_cursor_client(public, recorded):
    # The saved client revision also counts non-Power notifications. Bind the
    # freshly decoded Power revision only after verifying the physical seat and zones.
    raw = public.to_dict()
    cursor = recorded["log_position"]
    if (raw.get("turn") or 0) != (recorded.get("turn") or 0):
        raise ValueError(f"Different public turn at Power line {cursor}")
    if raw.get("local_player_id") != recorded.get("local_player_id"):
        raise ValueError(f"Different local seat at Power line {cursor}")

    def entities(data, zone):
        return [(c["entity_id"], c["card_id"], c["position"]) for c in data.get(zone, [])]

    for zone in ("board", "hand", "shop"):
        if entities(raw, zone) != entities(recorded, zone):
            raise ValueError(f"Different public {zone} at Power line {cursor}")
    return dict(recorded, revision=public.revision)


def replay_gesture_target(policy, snapshot, decision, *, hero_powers):
    if not direct_target_choice(snapshot, decision.binding, hero_powers=hero_powers):
        return None
    context = prospective_target(snapshot, decision)
    context["remaining_actions"] = max(0, snapshot["remaining_actions"] - 1)
    if "used_actions" in snapshot:
        context["used_actions"] = snapshot["used_actions"] + 1
    return policy.decide(context, bind_actions(context))


def replay(folder, deployment, label, *, compare_head=False, audit_current_budget=False):
    policy = DesktopPolicy(ReleasePolicy(label, deployment), deployment, LiveLog(folder, deployment=deployment))
    if compare_head and not hasattr(policy.network.model, "head"):
        raise ValueError("Economic-head comparison requires a unified policy")
    acceptance = folder / "acceptance.json"
    diagnostic = folder / "post-stop" / "diagnostic.json"
    receipt_path = acceptance if acceptance.is_file() else diagnostic
    receipt = read(receipt_path) if receipt_path.is_file() else {}
    archive_root = receipt_path.parent if receipt else folder
    archived = receipt.get("raw_power") or {}
    session = read(folder / "session.json")
    manifest_path, = (archive_root / "session-archives").glob("*/manifest.json")
    manifest = read(manifest_path)
    power = manifest_path.parent / "raw" / manifest["session"] / "Power.log"
    power_file, = (item for item in manifest["files"] if PureWindowsPath(item["target"]).name == "Power.log")
    source_sha = digest(power)
    if (power.stat().st_size != power_file["bytes"] or source_sha != power_file["sha256"]
            or (archived and source_sha != archived["sha256"])):
        raise ValueError("Power.log differs from its archived evidence")
    own = policy.sha == session["checkpoint_sha256"]
    reader = LogReader(folder)
    reader.state.balanced_async_blocks = True
    lobby = read(folder / "lobby-observation.json")
    profile = read(PROJECT / "desktop/legacy_client/258741.json")
    projector = AdaptiveProjector(profile, policy.card_info)
    geometry = PracticalGeometry(profile)
    projector.observe_lobby(lobby["game_id"], lobby["races"])
    count, same, identical, regenerated, changed_logits = 0, 0, 0, 0, 0
    verified_targets = Counter()
    planned_targets = Counter()
    budget_comparison = Counter()
    head_changes = Counter()
    kinds = Counter()
    public_coverage = Counter()
    seen_turns = set()
    rawrecord = next(r for r in manifest["files"] if r["target"].replace("\\","/").endswith("/Power.log"))
    anchor = rawrecord["source_mtime_ns"] / 1e9
    with power.open(encoding="utf-8-sig") as stream:
        for row in decisions(folder):
            snap = row["snapshot"]
            # Traces written before the per-snapshot cap used 100 and may contain
            # the historical cardless Timewarp slot in their recorded view.
            snap.setdefault("action_cap", 100)
            original = row["decision"]
            data = snap["client"]
            position = data["log_position"]
            if snap["game_id"] != lobby["game_id"] or position < reader.state.power_lines:
                raise ValueError("Reversed or cross-match public observation")
            while reader.state.power_lines < position:
                line = next(stream)
                reader.feed(line.rstrip("\r\n"), anchor=anchor)
            if not own:
                # Regenerate the ordinary public view at the archived cursor. Virtual
                # target decisions keep their recorded choices and their own action mask.
                reader.caught_up = True
                reader.public_observation = reader.state.observe(source_updated_at=reader.latest_time)
                aligned = raw_cursor_client(reader.public_observation, data)
                fresh = projector.build_public(reader, aligned, now=snap["captured_at"])
                policy.enrich_snapshot(fresh, reader, aligned)
                historical, current = snap["view"], fresh["view"]
                for field in ("global","board","hand","shop","opponents"):
                    historical[field] = current[field]
                if historical["pending"] == current["pending"] and len(historical["choices"]) == len(current["choices"]):
                    if [c.get("card_id") for c in historical["choices"]] == [c.get("card_id") for c in current["choices"]]:
                        historical["choices"] = current["choices"]
                public_coverage["decision_rows"] += 1
                public_coverage["turn_spend_known"] += int(historical["global"].get("gold_spent_turn") is not None)
                public_coverage["beast_bonus_known"] += int(historical["global"].get("beast_bonus") is not None or historical["pending"] == 1)
                for shop in historical["shop"]:
                    public_coverage["shop_rows"] += 1
                    public_coverage["shop_currency_known"] += int(shop.get("purchase_resource") in ("free", "health", "gold"))
                for opponent in historical["opponents"]:
                    public_coverage["opponent_rows"] += 1
                    public_coverage["encounter_age_known"] += int(opponent is not None and opponent.get("encounter_age") is not None)
                regenerated += 1
            available = [Binding(**b) for b in row["bindings"]]
            decision = policy.decide(snap, available)
            if decision.mask_sha256 != original["mask_sha256"]:
                raise ValueError(f"Different authorized action mask at {position}")
            if decision.action == original["action"]:
                same += 1
            if decision.observation_sha256 == original["observation_sha256"]:
                identical += 1
            if compare_head:
                network = policy.network
                legal = network.np.zeros(network.engine.N_ACTIONS, dtype=bool)
                legal[[binding.action for binding in available]] = True
                inputs = [policy.last_inputs[k] for k in ("features", "cards")] + [legal]
                with network.torch.inference_mode():
                    raw = network.model.base(*(network.torch.from_numpy(x[None, :]) for x in inputs)).logits[0]
                    base_action = int(raw.masked_fill(~network.torch.from_numpy(legal), -float("inf")).argmax())
                if base_action != decision.action:
                    head_changes[(base_action, decision.action)] += 1
            changed_logits += int(decision.logits_sha256 != original["logits_sha256"])
            if own and (decision.action != original["action"]
                        or decision.observation_sha256 != original["observation_sha256"]
                        or decision.logits_sha256 != original["logits_sha256"]):
                raise ValueError(f"Original policy output not reproducible at {position}")
            if own:
                # Older clients recorded a hero-power target in a separate decision.
                target = replay_gesture_target(policy, snap, decision, hero_powers=original["binding"]["target"] is not None)
                if target is not None:
                    if target.binding.target != original["binding"]["target"]:
                        raise ValueError(f"Original pre-drag target not reproducible at {position}")
                    verified_targets[decision.binding.kind] += 1
            elif direct_target_choice(snap, decision.binding, hero_powers=True):
                selected = replay_gesture_target(policy, snap, decision, hero_powers=True).binding.target
                if selected not in decision.binding.targets:
                    raise ValueError(f"Target outside the server authorization at {position}")
                bound = replace(decision, binding=replace(decision.binding, target=selected))
                plan = geometry.plan(bound, snap)
                points, _ = geometry.locations(snap)
                hit = points["entity:"+str(selected)]
                if decision.binding.kind == "activate":
                    source = points["entity:"+str(decision.binding.source)]
                    if plan != [("click", list(source)), ("click", list(hit))]:
                        raise ValueError(f"Activation missed its source or target at {position}")
                elif plan[0][0] != "drag" or tuple(plan[0][2]) != tuple(hit):
                    raise ValueError(f"Drag missed the chosen entity at {position}")
                planned_targets[decision.binding.kind] += 1
            count += 1
            kinds[decision.binding.kind] += 1
            seen_turns.add(data["turn"])
            if audit_current_budget:
                cap = PROFILES[policy.action_profile].actions
                used = snap.get("used_actions", snap["action_cap"] - snap["remaining_actions"])
                adjusted = dict(snap, action_cap=cap, used_actions=used, remaining_actions=max(0,cap-used))
                already_frozen = data["turn"] in reader.freeze_submitted_turns
                candidates = [b for b in available if not (already_frozen and b.kind == "freeze")]
                budget_comparison["freeze_removed_rows"] += int(len(candidates) != len(available))
                # Hold all other historical legal options and public inputs fixed.
                # This isolates the effect of these two rules on the root choice.
                if not candidates or used >= cap:
                    budget_comparison["outside_comparison"] += 1
                else:
                    revised = policy.decide(adjusted, candidates)
                    budget_comparison["decisions"] += 1
                    budget_comparison["different_greedy_action"] += int(revised.action != decision.action)
    result = dict(model=label, checkpoint_sha256=policy.sha, engine=policy.network.engine.build_info()["source_hash"],
                mode="original-policy-replay" if own else "counterfactual-on-recorded-trajectory",
                real_source_sha256=source_sha, final_placement=archived.get("placement"), archived_match_passed=receipt.get("passed",False), decisions=count,
                rebuilt_public_views=regenerated, same_actions=same, identical_inputs=identical,
                verified_spell_targets=verified_targets["play"], verified_power_targets=verified_targets["hero_power"],
                offline_targeted_drags={k:v for k,v in planned_targets.items() if k != "activate"},
                offline_targeted_activations=planned_targets["activate"],
                observed_freeze_submission_turns=sorted(reader.freeze_submitted_turns),
                changed_logits=changed_logits, public_coverage=dict(public_coverage), turns=sorted(seen_turns,key=lambda x:x or 0), predicted_kinds=kinds)
    if compare_head:
        result["economic_head_changed_actions"] = sum(head_changes.values())
        result["economic_head_changes"] = [
            dict(bare=policy.network.engine.action_name(a), guided=policy.network.engine.action_name(b), count=n)
            for (a,b),n in head_changes.most_common()
        ]
    if audit_current_budget:
        result["current_budget_and_freeze_comparison"] = dict(budget_comparison)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("match", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--compare-head", action="store_true")
    parser.add_argument("--audit-current-budget", action="store_true",
                        help="Rescore recorded decisions with the current cap and observed client freeze submissions")
    args = parser.parse_args()
    deployment = OfficialDeployment.open(args.bundle)
    print(json.dumps(replay(args.match, deployment, args.model or deployment.default_model(),
                           compare_head=args.compare_head, audit_current_budget=args.audit_current_budget), ensure_ascii=False))
