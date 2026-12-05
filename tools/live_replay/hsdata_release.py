"""Audit a pinned hsdata build and emit a stable-index catalog for live replay."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from rehearse import identity_map, read_cards


CARD_TYPES = {
    "hero": 3, "minion": 4, "spell": 5, "quest": 5, "dark_gift": 5,
    "hero_power": 10, "quest_reward": 40, "tavern_spell": 42,
    "trinket_lesser": 44, "trinket_greater": 44,
}
STATIC_TAGS = {"atk": "ATK", "hp": "HEALTH", "tier": "TECH_LEVEL", "cost": "COST"}
GOLDEN_TAG = "BACON_TRIPLE_UPGRADE_MINION_ID"
NORMAL_TAG = "BACON_TRIPLED_BASE_MINION_ID"
SKIN_TAGS = {"BACON_SKIN", "BACON_SKIN_PARENT_ID", "HERO_POWER"}
POOL_TAGS = {"minion": "IS_BACON_POOL_MINION", "spell": "IS_BACON_POOL_SPELL", "timewarp": "BACON_TIMEWARPED"}


def source_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_definitions(paths):
    rows = {}
    tags = set(STATIC_TAGS.values()) | set(POOL_TAGS.values()) | SKIN_TAGS | {"CARDTYPE", GOLDEN_TAG, NORMAL_TAG}
    for path in paths:
        for _, entity in ET.iterparse(path, events=("end",)):
            if entity.tag != "Entity":
                continue
            card_id = entity.attrib["CardID"]
            values = {tag.attrib["name"]: int(tag.attrib["value"])
                      for tag in entity.findall("Tag")
                      if tag.attrib.get("name") in tags and "value" in tag.attrib}
            row = {"id": card_id, "dbf": int(entity.attrib["ID"]), "tags": values}
            if card_id in rows and rows[card_id] != row:
                raise ValueError(f"Conflicting definitions for {card_id}")
            rows[card_id] = row
            entity.clear()
    return rows


def audit(stable, definitions):
    by_dbf = defaultdict(list)
    for card in definitions.values():
        if card["dbf"] > 0:
            by_dbf[card["dbf"]].append(card)
    mapped = identity_map(stable, definitions.values())
    positions = {card["id"]: index for index, card in enumerate(stable)}

    def compatible(card, definition):
        card_type = CARD_TYPES.get(card["kind"])
        return card_type is not None and card_type == definition["tags"].get("CARDTYPE")

    for card, found in zip(stable, mapped, strict=True):
        normal = positions.get(card.get("normal"))
        if found["status"] == "unresolved" and not card["dbf"] and normal is not None:
            parent_id = mapped[normal]["release_id"]
            if parent_id and compatible(stable[normal], definitions[parent_id]):
                golden_dbf = definitions[parent_id]["tags"].get(GOLDEN_TAG)
                candidates = by_dbf.get(golden_dbf, ())
                if len(candidates) == 1 and candidates[0]["id"] != parent_id:
                    found.update(release_id=candidates[0]["id"], status="golden_relationship")
        if found["release_id"] and not compatible(card, definitions[found["release_id"]]):
            found.update(release_id=None, status="card_type_conflict")

    # The engine uses one slot for both tokens summoned by U'cha. Their
    # displayed stats come from live entities, so the XML base stats may differ.
    normal_token = definitions.get("BG37_330t")
    premium_token = definitions.get("BG37_330_Gt")
    parent = positions.get("PRE15_136214")
    token_slot = positions.get("S15_MONKEY")
    if (parent is not None and mapped[parent]["release_id"] == "BG37_330"
            and token_slot is not None and mapped[token_slot]["status"] == "unresolved"
            and normal_token is not None and premium_token is not None
            and normal_token["dbf"] == 136216 and premium_token["dbf"] == 136217
            and compatible(stable[token_slot], normal_token) and compatible(stable[token_slot], premium_token)
            and normal_token["tags"].get(GOLDEN_TAG) == premium_token["dbf"]
            and premium_token["tags"].get(NORMAL_TAG) == normal_token["dbf"]
            and all(token["id"] not in positions for token in (normal_token, premium_token))
            and all(row["release_id"] not in (normal_token["id"], premium_token["id"]) for row in mapped)):
        mapped[token_slot].update(release_id=normal_token["id"], status="shared_engine_token",
                                  aliases=[premium_token["id"]])

    claims = Counter(row["release_id"] for row in mapped if row["release_id"])
    result = []
    for card, found in zip(stable, mapped, strict=True):
        mapped_card = dict(card)
        mapped_card.pop("official_id", None)
        release_id = found["release_id"]
        if release_id and claims[release_id] != 1:
            found.update(release_id=None, status="shared_release_id")
        elif release_id:
            source = definitions[release_id]
            found["release_dbf"] = source["dbf"]
            found["static_tag_differences"] = {
                key: [card[key], source["tags"].get(tag, 0)]
                for key, tag in STATIC_TAGS.items() if card[key] != source["tags"].get(tag, 0)
            }
            if release_id != card["id"]:
                mapped_card["official_id"] = release_id
        result.append(mapped_card)
    return result, mapped


def hero_skin_aliases(stable, mapped, definitions):
    base_ids = defaultdict(list)
    for card, row in zip(stable, mapped, strict=True):
        if row["release_id"] and card["kind"] == "hero":
            base_ids[row["release_dbf"]].append((card["id"], row["release_id"]))
    occupied = {card["id"] for card in stable} | {row["release_id"] for row in mapped}
    aliases = {}
    for skin in definitions.values():
        tags = skin["tags"]
        parents = base_ids.get(tags.get("BACON_SKIN_PARENT_ID"), ())
        if tags.get("BACON_SKIN") != 1 or tags.get("CARDTYPE") != 3 or len(parents) != 1 or skin["id"] in occupied:
            continue
        stable_id, official_id = parents[0]
        if tags.get("HERO_POWER") and tags["HERO_POWER"] == definitions[official_id]["tags"].get("HERO_POWER"):
            aliases[skin["id"]] = stable_id
    return aliases


def pool_flag_differences(stable, mapped, definitions):
    """Compare static tags with simulated admission. Live rules remain separate."""
    diff = {}
    for pool, tag in POOL_TAGS.items():
        rule_ids = {row["release_id"] for card, row in zip(stable, mapped, strict=True)
                    if row["release_id"] and pool in card["pools"]}
        xml_ids = {row["id"] for row in definitions.values() if row["tags"].get(tag) == 1}
        diff[pool] = {"tag": tag, "rules_count": len(rule_ids), "xml_count": len(xml_ids),
                      "common_count": len(rule_ids & xml_ids), "only_xml": sorted(xml_ids - rule_ids),
                      "only_rules": sorted(rule_ids - xml_ids)}
    return diff


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--catalog", type=Path, required=True)
    cli.add_argument("--xml", type=Path, nargs="+", required=True)
    cli.add_argument("--build", required=True)
    cli.add_argument("--commit", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    stable = read_cards(args.catalog)
    definitions = read_definitions(args.xml)
    aliased, rows = audit(stable, definitions)
    skins = hero_skin_aliases(stable, rows, definitions)
    tokens = {alias: row["stable_id"] for row in rows for alias in row.get("aliases", ())}
    previews = [row for row in rows if row["stable_id"].startswith("PRE15_")]
    counts = Counter(row["status"] for row in rows)
    preview_counts = Counter(row["status"] for row in previews)
    meta = {"build": args.build, "hsdata_commit": args.commit, "stable_sha256": source_hash(args.catalog),
            "xml_sha256": {path.name: source_hash(path) for path in args.xml},
            "count": len(aliased), "definitions": len(definitions)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "replay-catalog.json").write_text(
        json.dumps({"meta": meta, "cards": aliased, "aliases": {**skins, **tokens}}, ensure_ascii=False), encoding="utf-8")
    report = {"meta": meta, "status_counts": counts, "preview_counts": preview_counts,
              "preview_with_static_differences": sum(bool(row.get("static_tag_differences")) for row in previews),
              "pool_flags": pool_flag_differences(stable, rows, definitions), "hero_skin_aliases": skins,
              "combat_token_aliases": tokens, "rows": rows}
    (args.output / "mapping-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"definitions": len(definitions), "mapped": counts, "preview": preview_counts, "hero_skins": len(skins),
                      "preview_with_static_differences": report["preview_with_static_differences"]}))


if __name__ == "__main__":
    main()
