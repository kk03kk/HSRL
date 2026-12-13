"""Compare a completed desktop archive with a local HDT Battlegrounds record."""
import argparse
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET


def compare(folder, history):
    def read(name):
        return json.loads((folder / f"{name}.json").read_bytes())

    result = read("result")
    client = read("status")["client"]
    if not result.get("game_id") or client["game_id"] != result["game_id"]:
        raise ValueError("game identity mismatch")
    started = read("session")["started_at"]
    hero = client["hero"]["card_id"]
    matches = []
    for game in ET.parse(history).getroot().findall("Game"):
        if (not hero or game.get("Hero") != hero or game.get("Duos", "").lower() != "false"
                or game.get("FriendlyGame", "").lower() != "false"):
            continue
        stamp = datetime.fromisoformat(game.attrib["StartTime"])
        if stamp.tzinfo and abs(stamp.timestamp() - started) <= 30:
            matches.append(game)
    if len(matches) != 1:
        raise ValueError(f"expected one matching HDT game, found {len(matches)}")
    game = matches[0]
    placement = int(game.get("Placement") or game.attrib["Placemenent"])
    before, after = (int(game.attrib[k]) for k in ("Rating", "RatingAfter"))
    board = []
    for unit in game.findall("FinalBoard/Minion"):
        tags = {t.get("Tag"): t.get("Value") for t in unit.findall("Tags")}
        board.append((unit.findtext("CardId"), tags.get("47"), tags.get("45")))
    local = [(m["card_id"], str(m["attack"]), str(m["health"])) for m in client["board"]]
    return dict(hero=hero, placement=placement, placement_matches=placement == int(result["placement"]),
                rating_before=before, rating_after=after, rating_change=after-before,
                hdt_slots=len(board), client_slots=len(local),
                same_units_any_order=sum((Counter(board) & Counter(local)).values()),
                same_card_in_slot=sum(a[0] == b[0] for a, b in zip(board, local)),
                same_card_and_stats=sum(a == b for a, b in zip(board, local)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", type=Path)
    parser.add_argument("--history", type=Path)
    args = parser.parse_args()
    path = args.history or Path(os.environ["APPDATA"]) / "HearthstoneDeckTracker/BgsLastGames.xml"
    print(json.dumps(compare(args.match, path), ensure_ascii=False))
