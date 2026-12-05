"""Read-only 37.2 card identity and historical Power.log rehearsal.

Produces evidence for a future release adapter. It reads files and never emits input.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from legacy_protocol.model import Kind, Phase
from legacy_protocol.power import PowerState


def read_cards(path):
    return read_catalog(path)[0]


def read_catalog(path):
    document = json.loads(path.read_bytes())
    if isinstance(document, dict):
        return document["cards"], document.get("aliases", {})
    return document, {}


def replay_index(stable, release, mapping, extra_aliases=None):
    release_ids = {row["id"] for row in release}
    claims = defaultdict(set)
    for index, row in enumerate(stable, 1):
        for alias in (row["id"], row.get("official_id")):
            if alias and alias not in release_ids:
                claims[alias].add(index)
    for row in mapping:
        if row["release_id"]:
            claims[row["release_id"]].add(row["stable_index"])
    if extra_aliases:
        stable_ids = {card["id"]: index for index, card in enumerate(stable, 1)}
        for alias, canonical in extra_aliases.items():
            if canonical not in stable_ids:
                raise ValueError(f"Alias {alias} has no stable card {canonical}")
            if alias not in release_ids:
                claims[alias].add(stable_ids[canonical])
    return {alias: next(iter(indices)) for alias, indices in claims.items() if len(indices) == 1}


def identity_map(stable, release):
    by_id = {}
    by_dbf = defaultdict(list)
    for row in release:
        cid = row["id"]
        if cid in by_id:
            raise ValueError(f"duplicate release ID {cid}")
        by_id[cid] = row
        dbf = int(row.get("dbf", row.get("dbfId", 0)) or 0)
        if dbf > 0:
            by_dbf[dbf].append(row)

    proposed = []
    claims = defaultdict(list)
    for index, row in enumerate(stable, 1):
        expected = int(row.get("dbf", 0) or 0)
        names = [row.get("official_id"), row["id"]] if not row["id"].startswith("PRE15_") else [row.get("official_id")]
        exact = [by_id[n] for n in dict.fromkeys(names) if n and n in by_id]
        candidates = exact or (by_dbf[expected] if expected > 0 else [])
        if len(candidates) == 1:
            found = candidates[0]
            actual = int(found.get("dbf", found.get("dbfId", 0)) or 0)
            compatible = all(not row.get(k) or not found.get(k) or row[k] == found[k] for k in ("kind",))
            if (expected > 0 and actual != expected) or not compatible:
                chosen, status = None, "identity_conflict"
            else:
                chosen, status = found["id"], "exact_id" if exact else "dbf"
        elif candidates:
            chosen, status = None, "ambiguous"
        else:
            chosen, status = None, "unresolved"
        proposed.append({"stable_index":index, "stable_id":row["id"], "release_id":chosen,
                         "expected_dbf":expected, "status":status})
        if chosen:
            claims[chosen].append(index)
    for indexes in claims.values():
        if len(indexes) > 1:
            for index in indexes:
                proposed[index-1]["status"] = "shared_release_id"
                proposed[index-1]["release_id"] = None
    return proposed


def check_mapping(stable):
    sample = []
    wanted = {}
    for i, card in enumerate(stable, 1):
        if not card["id"].startswith("PRE15_") or not card["dbf"] or not card.get("official_id"):
            continue
        wanted[i] = card["official_id"]
        sample.append({"id":card["official_id"], "dbfId":card["dbf"], "kind":card["kind"]})
    result = identity_map(stable, sample)
    assert all(result[i-1]["release_id"] == cid for i,cid in wanted.items())
    assert [r["stable_id"] for r in result] == [c["id"] for c in stable]
    base = [{"id":"One","dbf":5,"kind":"minion"},{"id":"PRE15_7","dbf":0,"kind":"minion"}]
    assert identity_map(base,[{"id":"One","dbfId":7}])[0]["status"] == "identity_conflict"
    assert identity_map(base,[{"id":"Coincidental","dbfId":0}])[1]["status"] == "unresolved"
    assert identity_map([{"id":"PRE15_5","dbf":5}],
                        [{"id":"A","dbfId":5},{"id":"B","dbfId":5}])[0]["status"] == "ambiguous"
    try:
        identity_map(base,[{"id":"One","dbfId":5},{"id":"One","dbfId":5}])
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate ID accepted")
    return {"mode":"known_alias_and_synthetic_collision_rehearsal", "confirmed_aliases":len(wanted),
            "stable_positions":len(stable), "rejects_duplicate_ambiguous_conflicting_and_zero_dbf_only":True}


def card_view(card, index):
    return {"entity":card.entity_id,"card":card.card_id,"index":index.get(card.card_id),
            "position":card.position, "attack":card.attack,"health":card.health}


def project(observation, index, layout):
    visible = {zone: [card_view(c,index) for c in getattr(observation,zone)]
               for zone in ("hand","board","shop","choices")}
    by_zone = {z:{r["entity"]:i for i,r in enumerate(rows)} for z, rows in visible.items()}
    action_map = {Kind.REFRESH:"A_REFRESH", Kind.UPGRADE:"A_UPGRADE", Kind.FREEZE:"A_FREEZE", Kind.END:"A_END"}
    mapped = set()
    recognized = Counter()
    unsupported = Counter()
    for action in observation.actions:
        kind = action.kind
        recognized[str(kind)] += 1
        if kind in action_map and action.target is None:
            mapped.add(layout[action_map[kind]])
        elif kind == Kind.BUY and action.source in by_zone["shop"] and action.target is None:
            mapped.add(layout["A_BUY"]+by_zone["shop"][action.source])
        elif kind == Kind.SELL and action.source in by_zone["board"] and action.target is None:
            mapped.add(layout["A_SELL"]+by_zone["board"][action.source])
        elif kind == Kind.CHOOSE and action.source in by_zone["choices"] and action.target is None:
            mapped.add(layout["A_CHOOSE"]+by_zone["choices"][action.source])
        else:
            unsupported[str(kind)] += 1
    if observation.options_pending or not observation.ready:
        mapped.clear()
    return {"revision":observation.revision,"turn":observation.turn,"phase":str(observation.phase),
            "gold":observation.gold, "tier":observation.tavern_tier, "cards":visible,
            "evidence_only_action_indices":sorted(mapped), "action_kinds":dict(recognized),
            "unmapped_action_kinds":dict(unsupported)}


def replay(path, index, layout, player_id=None):
    state = PowerState(player_id)
    pending_group = None
    samples = []
    signature = set()
    totals = Counter()
    actions = Counter()
    unknown = set()
    digest = hashlib.sha256()

    def capture():
        obs = state.observe()
        if obs.phase not in (Phase.RECRUIT, Phase.CHOICE) or not obs.local_player_id or not obs.actions or not obs.ready:
            return
        frame = project(obs,index,layout)
        key = json.dumps({k:v for k,v in frame.items() if k!="revision"},sort_keys=True)
        if key in signature:
            return
        signature.add(key)
        totals[str(obs.phase)] += 1
        totals["mapped_partial_frames"] += bool(frame["evidence_only_action_indices"])
        actions.update(frame["action_kinds"])
        for cards in frame["cards"].values():
            unknown.update(x["card"] for x in cards if x["index"] is None)
        if len(samples) < 12:
            samples.append(frame)

    with path.open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            if not raw.endswith(b"\n"):
                totals["partial_tail_ignored"] += 1
                break
            line = raw.decode("utf-8-sig").rstrip("\r\n")
            group = next((kind for kind in ("DebugPrintOptions","DebugPrintEntityChoices") if kind in line),None)
            if pending_group and pending_group != group:
                capture()
            state.feed(line)
            pending_group = group
            totals["lines"] += 1
    if pending_group:
        totals["unclosed_option_group_ignored"] += 1
    obs = state.observe()
    return {"input_sha256":digest.hexdigest(),"build":state.build,"counts":dict(totals),
            "actions":dict(actions),"unknown_card_ids":sorted(unknown),"sample_frames":samples,
            "complete_receipts_in_tail":sum(a.complete for a in state.resolutions),
            "last_phase":str(obs.phase),"turn":obs.turn,"mode":obs.mode}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog",type=Path,required=True)
    parser.add_argument("--layout-receipt",type=Path,required=True)
    parser.add_argument("--power-log",type=Path)
    parser.add_argument("--release-cards",type=Path)
    parser.add_argument("--player-id",type=int)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    stable, extra_aliases = read_catalog(args.catalog)
    layout = json.loads(args.layout_receipt.read_bytes())["layout"]
    value = {"mapping_rehearsal":check_mapping(stable)}
    release = []
    mapping = []
    if args.release_cards:
        release = read_cards(args.release_cards)
        mapping = identity_map(stable,release)
        value["release_mapping"] = {"source_sha256":hashlib.sha256(args.release_cards.read_bytes()).hexdigest(),
                                   "status_counts":Counter(row["status"] for row in mapping),"rows":mapping}
    if args.power_log:
        index = replay_index(stable, release, mapping, extra_aliases)
        value["log_rehearsal"] = replay(args.power_log,index,layout,args.player_id)
    args.out.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print({k:v.get("counts",v.get("status_counts",v))
           for k,v in value.items() if k!="release_mapping"})


if __name__ == "__main__":
    main()
