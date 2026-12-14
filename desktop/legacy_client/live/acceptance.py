"""Verify this match's model choices against the archived transaction ledger."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import PureWindowsPath


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def magnetic_target_matches(root,event,owner):
    from .verification import root_attaches_source_to_target
    submitted=root.submission or {}
    if (event["target"] is None or root.source!=event["source"] or submitted.get("source")!=root.source
            or submitted.get("owner")!=owner or submitted.get("option_id")!=event["option_id"]
            or not 0<submitted.get("log_position",0)<root.log_position):
        return False
    stack=root.stacked_magnetic_attachment
    # The decoder links the played source to (existing enchantment, host).
    return (root.target==event["target"] or bool(stack and stack[1]==event["target"]) or
            root_attaches_source_to_target(root.entity_changes,root.source,event["target"]))


def record_authorized_turn(state,line,offered):
    choice="GameState.DebugPrintEntityChoices()" in line and "Entities[" in line
    option="GameState.DebugPrintOptions()" in line and "error=NONE " in line
    if not (choice or option) or state.mode!="GT_BATTLEGROUNDS":return
    pid=state.local_player_id
    player=state.entities.get(state.players.get(pid))
    if not player:return
    turn=player.tags.get("TURN","")
    if not turn.isdigit() or int(turn)<1 or int(turn) in offered:return
    if choice:
        request=state.choice or {}
        if request.get("owner")!=pid or request.get("type")!="GENERAL" or not state.choice_rows:return
        proof=dict(kind="local_choice",id=request["id"])
    else:
        row=state.current_option or {}
        entity=state.entities.get(row.get("entity"))
        if not entity or row.get("error")!="NONE" or str(entity.tags.get("CONTROLLER"))!=str(pid):return
        if not ("reroll_button" in entity.card_id.lower() or "techup" in entity.card_id.lower()
                or "dragbuy" in entity.card_id.lower() and row.get("targets")):return
        proof=dict(kind="local_option",id=row["id"])
    obs=state.observe()
    if obs.phase.value in ("recruit","choice"):
        offered[int(turn)]=dict(proof,log_position=state.power_lines)


def shop_button_receipt(matches, event, owner):
    # A manual refresh can reuse the same button entity several times while
    # the controller is still waiting. One intent covers at most one send.
    if not matches:
        return []
    root = min(matches, key=lambda item: item.log_position)
    sent = root.submission or {}
    if (sent.get("source") == event["source"] and sent.get("owner") == owner
            and sent.get("option_id") == event["option_id"] and sent.get("target") == 0
            and sent.get("sub_option_id") == -1 and 0 < sent.get("log_position", 0) < root.log_position):
        return [root]
    return []


def replay_power(folder, archive, receipts, market_requests):
    from .logs import LogReader
    manifests = list((folder / "session-archives").glob("*/manifest.json"))
    if len(manifests) != 1 or not archive["complete"]:
        raise ValueError("无法唯一定位本局客户端原始归档")
    manifest = json.loads(manifests[0].read_bytes())
    row, = (r for r in manifest["files"] if PureWindowsPath(r["target"]).name == "Power.log")
    path = manifests[0].parent / "raw" / manifest["session"] / "Power.log"
    with path.open("rb") as stream:
        if path.stat().st_size != row["bytes"] or hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError("Power.log 原始字节摘要不一致")
    needed = {pos for receipt in receipts for pos in receipt["receipt_positions"]}
    reader = LogReader(folder)
    reader.state.balanced_async_blocks = True
    observed = {}
    sent_options = set()
    confirmed_options = set()
    confirmed_choices = set()
    choice_receipts = {}
    owned_offers = {}
    conceded = False
    offered = {}
    anchor = row["source_mtime_ns"] / 1e9
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            reader.feed(line.rstrip("\r\n"), anchor=anchor)
            record_authorized_turn(reader.state,line,offered)
            if "GameState.DebugPrintEntityChoices()" in line and "Entities[" in line:
                state=reader.state
                request=state.choice or {}
                if (state.local_player_id is not None and request.get("owner")==state.local_player_id
                        and request.get("type") in ("GENERAL","MULLIGAN")
                        and request.get("min")==request.get("max")==1 and len(state.choice_rows)>=2):
                    owned_offers[str(request["id"])]=list(state.choice_rows.values())
            if "GameState.SendOption()" in line and "selectedOption=" in line:
                sent_options.add(reader.state.power_lines)
            if "tag=PLAYSTATE value=" in line:
                player = reader.state.entities.get(reader.state.players.get(reader.state.local_player_id))
                if player and player.tags.get("PLAYSTATE") in ("CONCEDED", "8"):
                    conceded = True
            if reader.state.resolutions and reader.state.power_lines in needed:
                raw = reader.state.resolutions[-1]
                if raw.log_position == reader.state.power_lines:
                    observed[raw.log_position] = raw
    if reader.state.generation != 1 or not reader.history_complete or not reader.combat_seen:
        raise ValueError("Power.log 未记录同一完整开局和战斗")
    verified = 0
    unverified = []
    for event in receipts:
        kind = event["action_kind"]
        expected = {"move":"reorder","magnetize":"play","dark_gift":"activate"}.get(kind,kind)
        matches = [observed[p] for p in event["receipt_positions"] if p in observed
                   and observed[p].kind == expected and observed[p].source == event["source"]
                   and (observed[p].complete or observed[p].closed_by == "next_options")
                   and (magnetic_target_matches(observed[p],event,reader.state.local_player_id) if kind=="magnetize"
                        else event["target"] is None or observed[p].target==event["target"])]
        if kind in ("refresh","freeze"):
            matches = shop_button_receipt(matches, event, reader.state.local_player_id)
        if kind in ("buy","sell"):
            matches = [r for r in matches if r.submission
                       and r.submission.get("owner") == reader.state.local_player_id
                       and r.submission.get("target") == event["source"]
                       and r.submission.get("option_id") == event["option_id"]
                       and r.submission["log_position"] < r.log_position]
        if kind == "hero_power" and event["target"] is not None:
            matches = [r for r in matches if r.submission
                       and r.submission.get("owner") == reader.state.local_player_id
                       and r.submission.get("source") == event["source"]
                       and r.submission.get("option_id") == event["option_id"]
                       and r.submission.get("target") == event["target"]
                       and r.submission["log_position"] < r.log_position]
        if kind=="play":
            slot=event.get("model_position")
            positions={0} if slot is None else {slot+1}
            if slot==0:
                positions.add(0)
            matches=[r for r in matches if "model_position" in event and r.submission
                     and r.submission.get("owner")==reader.state.local_player_id
                     and r.submission.get("source")==event["source"]
                     and r.submission.get("option_id")==event["option_id"]
                     and r.submission.get("position") in positions
                     and r.submission["log_position"]<r.log_position]
        if kind == "choose":
            req = str(event["choice_id"])
            send = reader.choice_sends.get(req)
            matches = [r for r in matches if r.block_type == "CHOICE:" + req and send
                       and r.choice_owner == reader.state.local_player_id and send[0] == r.source and send[1] < r.log_position]
            if req in market_requests:
                debit = reader.market_debits.get(req)
                matches = [r for r in matches if debit and debit[0] == r.source and debit[1] == market_requests[req]
                           and debit[2] == r.log_position and debit[3] > debit[2]]
        if not matches:
            unverified.append(dict(decision_id=event['decision_id'],kind=kind))
            continue
        if kind == "choose":
            request = str(event["choice_id"])
            confirmed_choices.add(request)
            choice_receipts[request] = dict(entity=send[0], submitted_at_line=send[1],
                                            resolved_at_line=matches[0].log_position,
                                            paid=market_requests.get(request))
        else:
            confirmed_options.update(r.submission["log_position"] for r in matches if r.submission)
        verified += 1
    from .lifecycle import terminal_proof
    final = reader.state.observe().to_dict()
    terminal = terminal_proof(reader.state,final,history_complete=reader.history_complete)
    return dict(sha256=row["sha256"], verified=verified, unverified=unverified, combat_seen=reader.combat_seen,authorized_turns=offered,
                terminal=terminal["proof"] if terminal else None,
                placement=(final.get("hero") or {}).get("tags",{}).get("PLAYER_LEADERBOARD_PLACE"),
                conceded=conceded, unmatched_options=sorted(sent_options-confirmed_options),
                choice_receipts=choice_receipts, unmatched_choices=sorted(set(reader.choice_sends)-confirmed_choices),
                unhandled_offers={req:entities for req,entities in owned_offers.items() if req not in confirmed_choices},
                paid_choices={k:v[:2] for k,v in reader.market_debits.items()},
                unmatched_purchases=sorted(set(reader.market_debits)-set(market_requests)))


def check_match(folder, result):
    from .action_profiles import hsrl_can_freeze, shop_freeze_state
    errors = []
    coverage_errors = []
    decisions = {r["decision_id"]: r for r in records(folder / "decisions.jsonl")}
    for d in decisions.values():
        conflicts = d.get("binding_conflicts")
        if conflicts:
            # Ambiguous slots excluded before inference reduce coverage.
            # An exposed or executed ambiguous slot still blocks continuation.
            if any(int(slot) == d["action"] or int(slot) in d["legal"] for slot in conflicts):
                errors.append("冲突动作仍在可选范围内或已执行")
            else:
                coverage_errors.append("部分模型动作槽对应多个不同服务器选项，已屏蔽并记录，动作接口未完整验收")
    target_choices = defaultdict(set)
    for child in decisions.values():
        parent_id = child.get("parent_decision_id")
        if (parent_id in decisions and decisions[parent_id]["kind"] in ("play","activate","hero_power","branch")
                and child["kind"] == "target" and child.get("role") == "model"
                and child["game_id"] == decisions[parent_id]["game_id"]
                and child["turn"] == decisions[parent_id]["turn"]
                and child["checkpoint_sha256"] == result["model_sha256"]
                and child["action"] in child["legal"] and child["target"] == child["source"]):
            target_choices[parent_id].add(child["target"])
    events = [r for r in records(folder / "agent-events.jsonl") if r["event"] in (
        "applied","expired_unverified_purchase","expired_closed_turn_input")
        or r.get("model_choice_applied") is False or r["event"].startswith("retired_externally_resolved_")]
    receipts = [r for r in events if r["event"] == "applied"]
    if any(r["event"]=="expired_unverified_purchase" for r in events):
        coverage_errors.append("上回合购买结果缺少回执，新回合已重新决策")
    if any(r["event"]=="expired_closed_turn_input" for r in events):
        coverage_errors.append("有操作在旧回合结束时仍缺少回执，已归档并从新回合恢复")
    applied_ids = {r["decision_id"] for r in receipts}
    last_by_turn = {}
    for d in decisions.values():
        if d["turn"] and d.get("role", "model") == "model":
            last_by_turn[d["turn"]] = d
    missed = [turn for turn, d in last_by_turn.items() if d["kind"] != "end"
              and d["decision_id"] not in applied_ids and d.get("parent_decision_id") not in applied_ids]
    if missed:
        coverage_errors.append("回合结束前最后一个模型动作缺少回执：" + "、".join(map(str, missed)))
    swaps = [r for r in events if r["event"] == "retired_activation_swap"]
    if swaps:
        coverage_errors.append("发动时发生换位，已按客户端确认的实际站位重新决策")
    if any((r.get("model_choice_applied") is False and r not in swaps)
           or r["event"].startswith("retired_externally_resolved_") for r in events):
        errors.append("客户端处理的操作与待确认模型决定发生偏离")
    archive = json.loads((folder / "archive-status.json").read_bytes())
    if not (archive["complete"] and result.get("terminal_proof") and result.get("combat_seen")
            and 1 <= int(result.get("placement") or 0) <= 8 and not result.get("unresolved_input_archived")):
        errors.append("战斗、终局、名次或归档证据不完整")
    hero = None
    kinds = Counter()
    market_requests = {}
    offered = {d.get("choice_id") for d in decisions.values() if d["inferred_view"]["pending"] == 8}
    purchased = set()
    previous_freeze = {}
    freeze_turns = set()
    illegal_freezes = []
    for receipt in receipts:
        d = decisions.get(receipt.get("decision_id"))
        targets = target_choices.get(receipt.get("decision_id"))
        target_matches = (targets == {receipt["target"]} if targets else d and d["target"] == receipt["target"])
        if (d is None or d["game_id"] != result["game_id"] or d["checkpoint_sha256"] != result["model_sha256"]
                or d["action"] not in d["legal"] or d["action"] != receipt["action"]
                or d["source"] != receipt["source"] or not target_matches
                or d["kind"] in ("buy","sell","play","magnetize") and d.get("option_id") != receipt.get("option_id")
                or d["kind"] != receipt["action_kind"]):
            errors.append("操作回执与模型决定不一致")
            continue
        kinds[d["kind"]] += 1
        if d["kind"]=="play":
            receipt["model_position"]=d.get("position")
        if d["kind"] == "freeze":
            shop=d["pre"]["shop"]
            if ((d["inferred_view"].get("action_cap") == 150 and d["turn"] in freeze_turns)
                    or not hsrl_can_freeze(shop,previous_freeze.get(d["turn"], ()))):
                illegal_freezes.append(d["sequence"])
            freeze_turns.add(d["turn"])
            previous_freeze[d["turn"]]=shop_freeze_state(shop)
        else:
            previous_freeze.pop(d["turn"],None)
        if d["kind"] == "choose" and d["inferred_view"]["pending"] == 1:
            hero = d["source"]
        if d["kind"] == "choose" and d["inferred_view"]["pending"] == 8:
            layout = d["inferred_view"].get("market_row_entities", ())
            if d["source"] not in layout or d["action"] != 30 + layout.index(d["source"]):
                errors.append("时空酒馆模型槽位与实际货架顺序缺少对应证据")
            purchased.add(d["choice_id"])
            market_requests[str(d["choice_id"])] = next((int(c["cost"]) for c in d["pre"]["choices"]
                if c["entity_id"] == d["source"] and c.get("cost") is not None), -1)
    if illegal_freezes:
        errors.append("冻结决定违反正式掩码，决定序号："+"、".join(map(str,illegal_freezes)))
    if offered - purchased:
        coverage_errors.append("时空酒馆的模型选择缺少购买回执")
    first = next((d for d in decisions.values() if d["phase"] in ("recruit","choice") and d["turn"] == 1), None)
    first_hero = (first["pre"].get("hero") or {}).get("entity_id") if first else None
    if hero is None or first_hero is None:
        coverage_errors.append("缺少模型选英雄到第一回合本方英雄的同实体回执")
    elif first_hero != hero:
        errors.append("模型所选英雄与第一回合本方英雄实体不同")
    if not any(d["phase"] == "recruit" and (d["kind"] == "end" or kinds[d["kind"]])
               for d in decisions.values()):
        errors.append("缺少招募阶段的模型决定")
    try:
        power = replay_power(folder, archive, receipts, market_requests)
        if swaps and (len(swaps)!=1 or swaps[0].get("submission_position") not in power.get("unmatched_options",())):
            errors.append("无法复核发动时的换位提交")
        errors.extend(f"Power.log 无法核对决定 {r['decision_id']} ({r['kind']})" for r in power.get('unverified',[]))
        skipped=sorted(int(t) for t in power.get("authorized_turns",{}) if int(t) not in last_by_turn)
        if skipped:
            coverage_errors.append("服务端已提供本方招募或选择，但整回合没有模型决定："+"、".join(map(str,skipped)))
        if (power["terminal"] != result.get("terminal_proof") or str(power["placement"]) != str(result.get("placement"))
                or result.get("placement_source") != "stable"):
            errors.append("原始日志终局或名次与结算记录不同")
        if power["unmatched_purchases"]:
            coverage_errors.append("原始日志含有模型未确认的时空购买")
        if power.get("unmatched_options") or power.get("unmatched_choices"):
            coverage_errors.append("客户端存在没有对应模型回执的提交")
        if power.get("unhandled_offers"):
            coverage_errors.append("本方多选一请求没有模型确认，编号："+"、".join(power["unhandled_offers"]))
        if power.get("conceded"):
            errors.append("本方投降，未达到自然结算验收条件")
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        errors.append(str(exc))
        power = None
    safe_terminal=bool(power and not errors)
    errors.extend(coverage_errors)
    return dict(passed=not errors, safe_terminal=safe_terminal, hero_entity=hero, receipts=dict(kinds), raw_power=power, errors=sorted(set(errors)))
