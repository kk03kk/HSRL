"""Build the Season 15 preview card table from pinned local reference inputs.

The early-access build supplies provisional DBF IDs and golden data. Blizzard's
patch notes override rotation flags. No installed module or sandbox is started.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "crates" / "taverngym" / "data"
EXPECTED_PREVIEW_SHA256 = "d0a7af96d98bcb1c2bff3c9af86769310f41e026a83a4bd769fc830d556c98f1"
SOURCE_URL = "https://hearthstone.blizzard.com/en-us/news/24316976/"
SECTIONS = {
    "minion": [
        "Removed-Minions", "New-Minions", "Returning-Minions",
        "Returning-Minions-with-Changes", "Changed-Minions",
    ],
    "spell": [
        "Removed-Tavern-Spells", "New-Tavern-Spells", "Returning-Tavern-Spells",
        "Returning-Tavern-Spells-with-Changes",
    ],
    "timewarp": [
        "Removed-Minor-Timewarp", "New-Minor-Timewarp", "Returning-Minor-Timewarp",
        "Returning-with-Changes-Minor-Timewarp", "Removed-Major-Timewarp",
        "New-Major-Timewarp", "Returning-Major-Timewarp", "Returning-with-Changes-Major-Timewarp",
    ],
    "trinket_lesser": ["Removed-Lesser-Trinkets", "Returning-Lesser-Trinkets"],
    "trinket_greater": ["Removed-Greater-Trinkets"],
}


def key(name):
    return " ".join(name.replace("’", "'").casefold().split())


def announcement_rows(document, section):
    panel = document.select_one(f"#{section} .panel-body")
    if panel is None:
        raise ValueError(f"Official notes are missing {section}")
    paragraphs = panel.find_all("p", recursive=False)
    if paragraphs:
        return [(p.get_text(" ", strip=True), p.find_next_sibling("ul").get_text(" ", strip=True))
                for p in paragraphs]
    return [(li.get_text(" ", strip=True), "") for li in panel.select("ul > li")]


def preview_db(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED_PREVIEW_SHA256:
        raise ValueError("Unexpected preview reference binary")
    start = raw.index(b'{"meta":')
    return json.JSONDecoder().raw_decode(raw[start:].decode("utf-8", errors="replace"))[0]["cards"]


def table(old, preview, notes):
    baseline = {c["id"]: c for c in old}
    reference = {c["id"]: c for c in preview}
    announced = {
        pool: {section: announcement_rows(notes, section) for section in sections}
        for pool, sections in SECTIONS.items()
    }
    # Keep hotfix fields for cards with no Season 15 change. Preview membership
    # fills the ordinary roster, then explicit Blizzard rotation lists win.
    updated_names = {
        key(name) for sections in announced.values()
        for section, rows in sections.items() if "Chang" in section
        for name, _ in rows
    } | set(map(key, (
        "C'Thun", "Y'Shaarj", "Bananarama", "Diremuck Forager", "Sharptooth Snapper",
        "Lock and Load", "Frostwolf Fervor", "Tentacular", "Rapid Reanimation",
        "Stormpike Strength", "Boon of Beetles", "Twin Sky Lanterns", "Crocheted Sungill",
        "Automaton Portrait", "Stable Amalgamation", "Boom Controller",
    )))
    cards = []
    for original in old:
        c = dict(original)
        ref = reference.get(c["id"])
        if ref is not None:
            if key(c["name"]) in updated_names:
                for field in ("atk", "hp", "tier", "cost", "races", "keywords", "text", "text_zh"):
                    c[field] = ref[field]
            c["pools"] = list(ref["pools"])
            if key(c["name"]) in updated_names and ref.get("tw_types"):
                c["tw_types"] = ref["tw_types"]
        cards.append(c)
    cards.extend(dict(c) for c in preview if c["id"] not in baseline)

    by_name = {}
    for c in cards:
        c["pools"] = list(c["pools"])
        if not c["normal"]:
            by_name.setdefault(key(c["name"]), []).append(c)

    by_id = {card["id"]: card for card in cards}
    missing = []
    for pool, sections in announced.items():
        for section, rows in sections.items():
            remove = section.startswith("Removed")
            for name, description in rows:
                matches = by_name.get(key(name), [])
                if pool == "timewarp":
                    matches = [c for c in matches if c["tier"] in (3, 5)]
                elif pool == "spell":
                    matches = [c for c in matches if c["kind"] == "tavern_spell"]
                else:
                    matches = [c for c in matches if c["kind"] == pool]
                if not matches:
                    # The special Case of Y'Shaarj is a Deity, not a shop card.
                    if not remove:
                        missing.append(f"{section}: {name}")
                    continue
                membership = "trinket" if pool.startswith("trinket_") else pool
                if remove:
                    for c in matches:
                        if membership in c["pools"]:
                            c["pools"].remove(membership)
                elif section.startswith(("New", "Returning")):
                    # Prefer the card flagged by the preview table if it has a
                    # same-name historic printing. Honor returns the table missed.
                    tier = 3 if "Minor-Timewarp" in section else 5
                    eligible = [c for c in matches if pool != "timewarp" or c["tier"] == tier]
                    eligible = eligible or matches
                    chosen = next((c for c in eligible if membership in c["pools"]), eligible[-1])
                    if membership not in chosen["pools"]:
                        chosen["pools"].append(membership)
                    chosen["reachable"] = True
                    if pool == "timewarp":
                        new_text = description.split("New:")[-1]
                        cost = re.match(r"\s*\[(\d+) Cost\]", new_text)
                        if cost:
                            chosen["cost"] = int(cost[1])
                            if golden := by_id.get(chosen["golden"]):
                                golden["cost"] = chosen["cost"]

    # Tier-zero generated spell and the removed Dark Paradox variants must not
    # be promoted by the English name lookup above.
    for c in cards:
        if c["id"].startswith("BG36_360"):
            c["pools"] = [p for p in c["pools"] if p != "minion"]

    for c in cards:
        if c["id"] in ("BG34_Treasure_902", "BG34_Treasure_966"):
            c["pools"] = [pool for pool in c["pools"] if pool != "timewarp"]
            c["reachable"] = False
        elif c["id"] == "PRE15_136067":
            # Blizzard describes it as very rare. The exact server weight is unpublished.
            c["tw_weight"] = 5

    official_ids = {}
    for img in notes.select("img[alt]"):
        match = re.search(r"_(BG[A-Za-z0-9_]+)_enUS_.*-(\d+)_NORMAL", img["alt"])
        if match:
            official_ids[int(match[2])] = match[1]
    # The published artwork identifies the real client string for a subset.
    # Record aliases; do not change the ordered dense ID table mid-preview.
    for c in cards:
        if c["id"].startswith("PRE15_") and (alias := official_ids.get(c["dbf"])):
            c["official_id"] = alias

    meta = {
        "client_version": "37.2.preview.20261124",
        "server_patch": "37.2-hsrl",
        "source": SOURCE_URL,
        "reference_sha256": EXPECTED_PREVIEW_SHA256,
        "base": "HSRL 37.0.3, 3,983 stable dense indexes",
        "count": len(cards),
        "unmatched_official_names": missing,
    }
    return meta, cards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-core", type=Path, required=True)
    parser.add_argument("--official-html", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Explicit output for the historical preview reconstruction")
    args = parser.parse_args()
    baseline = json.loads((DATA / "cards.json").read_text(encoding="utf-8"))["cards"]
    notes = BeautifulSoup(args.official_html.read_bytes(), "html.parser")
    meta, cards = table(baseline, preview_db(args.preview_core), notes)
    rows = [json.dumps(card, ensure_ascii=False, separators=(",", ":")) for card in cards]
    header = '{"meta":' + json.dumps(meta, ensure_ascii=False) + ',"cards":[\n'
    args.out.write_text(header + ",\n".join(rows) + "\n]}\n", encoding="utf-8", newline="\n")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
