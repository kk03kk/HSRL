"""Check the frozen Season 15 card table against locally archived Blizzard notes."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from gen_season15 import DATA, SECTIONS, BeautifulSoup, announcement_rows, key


# Special-case entities mentioned in Minion Changes outside the ordinary Tavern
# and previous-game cards that have no source warband in independent HSRL episodes.
SPECIAL = {"y'shaarj": "BGFYM_011", "c'thun": "BGFYM_000", "stone age slab": "BG34_950"}
CROSS_GAME = {"timewarped thief": "BG34_Treasure_966", "timewarped master thief": "BG34_Treasure_902"}
LINKS = {
    "buddy": "minion",
    "hero_power": "hero_power",
    "spellcraft": "spell",
    "reward_card": "minion",
    "normal": "minion",
    "golden": "minion",
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def audit(notes, bundle):
    source = notes.read_bytes()
    raw = bundle.read_bytes().replace(b"\r\n", b"\n")
    document = BeautifulSoup(source, "html.parser")
    data = json.loads(raw)["cards"]
    legacy = json.loads((DATA / "cards.json").read_bytes())["cards"]
    cards = {c["id"]: c for c in data}
    pools = Counter(pool for card in data for pool in card["pools"])
    errors = []
    exceptions = []
    checks = Counter()

    if len(cards) != len(data):
        errors.append("duplicate card IDs")
    if [c["id"] for c in legacy] != [c["id"] for c in data[:len(legacy)]]:
        errors.append("legacy dense positions differ")
    aliases = set()
    for c in data:
        if alias := c.get("official_id"):
            if alias in cards or alias in aliases:
                errors.append(f"{c['id']}: non-unique alias {alias}")
            aliases.add(alias)
        for field, kind in LINKS.items():
            if cid := c.get(field):
                checks[field] += 1
                other = cards.get(cid)
                if other is None or other["kind"] != kind:
                    errors.append(f"{c['id']}: invalid {field} destination {cid}")
                    continue
                if field in ("normal", "golden"):
                    back = "golden" if field == "normal" else "normal"
                    if other[back] != c["id"]:
                        errors.append(f"{c['id']}: {field} link {cid} does not reciprocate")
                if field == "spellcraft" and not other.get("spellcraft_spell"):
                    errors.append(f"{c['id']}: {cid} missing Spellcraft classification")
        if c["pools"] and c["normal"]:
            errors.append(f"{c['id']}: golden printing in an offer pool")
        if "timewarp" in c["pools"] and (c["tier"] not in (3, 5) or c["cost"] < 1):
            errors.append(f"{c['id']}: invalid Timewarp tier or price")

    by_name = {}
    for c in data:
        if not c["normal"]:
            by_name.setdefault(key(c["name"]), []).append(c)
    rows = {}
    for pool, sections in SECTIONS.items():
        membership = "trinket" if pool.startswith("trinket_") else pool
        for section in sections:
            published = announcement_rows(document, section)
            rows[section] = len(published)
            for name, detail in published:
                slug = key(name)
                candidates = by_name.get(slug, [])
                if pool == "timewarp":
                    tier = 3 if "Minor" in section else 5
                    candidates = [c for c in candidates if c["tier"] == tier]
                shown = [c for c in candidates if membership in c["pools"]]
                label = f"{section}: {name}"
                if section.startswith("Removed"):
                    if shown:
                        errors.append(f"{label}: rotation still contains {shown[0]['id']}")
                    continue
                if pool == "timewarp" and slug in CROSS_GAME and not shown:
                    if CROSS_GAME[slug] not in cards:
                        errors.append(f"{label}: missing archived entity")
                    exceptions.append(f"{label}: requires a previous game's warband")
                    continue
                if section == "Changed-Minions" and slug in SPECIAL and not shown:
                    shown = [cards[SPECIAL[slug]]]
                    exceptions.append(f"{label}: special offer, not Tavern tiers 1–6")
                if len(shown) != 1:
                    errors.append(f"{label}: expected one matching active printing, found {len(shown)}")
                    continue
                c = shown[0]
                detail = detail.split("New:")[-1]
                if pool == "timewarp" and (price := re.match(r"\s*\[(\d+) Cost\]", detail)):
                    checks["published_timewarp_prices"] += 1
                    if c["cost"] != int(price[1]):
                        errors.append(f"{label}: cost {c['cost']} != {price[1]}")
                    if c["golden"] and cards[c["golden"]]["cost"] != c["cost"]:
                        errors.append(f"{label}: normal and golden prices differ")
                if pool == "minion":
                    if tier := re.search(r"\[Tier (\d+)\]", detail):
                        checks["published_minion_tiers"] += 1
                        if c["tier"] != int(tier[1]):
                            errors.append(f"{label}: tier {c['tier']} != {tier[1]}")
                    if stats := re.match(r"\s*(?:[A-Za-z /]+ )?(?:\[Tier \d+\]\s*)?(\d+)/(\d+)\.", detail):
                        checks["published_minion_stats"] += 1
                        if (c["atk"], c["hp"]) != (int(stats[1]), int(stats[2])):
                            errors.append(f"{label}: stats {c['atk']}/{c['hp']} != {stats[1]}/{stats[2]}")
    return {
        "notes_sha256": digest(source), "cards_sha256": digest(raw), "cards": len(cards),
        "legacy_dense_positions": len(legacy), "preview_entities": sum(i.startswith("PRE15_") for i in cards),
        "aliases": len(aliases), "pools": pools, "links_and_published_values": checks,
        "sections": rows, "published_rows": sum(rows.values()), "exceptions": exceptions, "errors": errors,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_notes_html", type=Path)
    args = parser.parse_args()
    report = audit(args.official_notes_html, DATA / "cards-37.2.json")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    raise SystemExit(bool(report["errors"]))
