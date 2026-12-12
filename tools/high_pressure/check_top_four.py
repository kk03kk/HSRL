"""Validate the top-four seat anchors in complete V3.1 arena traces."""
from collections import Counter, defaultdict


def check_top_four(rows, metadata, calibrated=False):
    ordered = defaultdict(list)
    for (turn, donor), entry in metadata.items():
        ordered[turn].append((entry["power"], donor))
    ranks = {}
    for turn, entries in ordered.items():
        for i, (_, donor) in enumerate(sorted(entries)):
            ranks[turn, donor] = (2 * i + 1) * 1000 // (2 * len(entries))

    result = Counter()
    for row in rows:
        log = row["warband"]
        focal = {fight["turn"] for fight in log["focal_combats"]}
        by_turn = defaultdict(list)
        for frame in log["installed"]:
            by_turn[frame["turn"]].append(frame)
        anchors = {}
        previous = {}
        for turn, frames in sorted(by_turn.items()):
            alive = len(frames) + int(turn in focal)
            used = set()
            for frame in frames:
                seat = frame["seat"]
                key = (frame["source_turn"], frame["donor"])
                if key in used:
                    raise ValueError((row["seed"], turn, "duplicate board", key))
                if calibrated:
                    current = metadata[key]
                    if frame["power"] != current.get("actual_power", current["power"]):
                        raise ValueError(("Unregistered board strength", key))
                    if seat in previous and (alive in (3, 4) or (alive == 2 and turn in focal)):
                        old = metadata[previous[seat]]
                        aura = current.get("undead_atk", 0)
                        if aura:
                            result["special_protected"] += 1
                        if alive == 2:
                            if (frame["power"] * 100 < 95 * old.get("actual_power", old["power"])
                                    or current["power"] * 100 < 95 * old["power"]
                                    or (aura and aura * 100 < 95 * old.get("undead_atk", 0))):
                                raise ValueError(("Duel floor violated", row["seed"], turn, seat))
                            result["duel_checked"] += 1
                if alive in (3, 4) and seat in previous:
                    prior = previous[seat]
                    anchor = anchors.setdefault(seat, ranks[prior])
                    rank = ranks[key]
                    available = (ranks[key[0], donor] for _, donor in ordered[key[0]]
                                 if (key[0], donor) not in used)
                    # Target jitter is at most 25 permille. Moving the target may
                    # change the closest donor by at most twice that distance.
                    closest = min(abs(other - anchor) for other in available)
                    if abs(rank - anchor) > closest + 50:
                        raise ValueError((row["seed"], turn, seat, anchor, rank, closest))
                    result["protected"] += 1
                    result["max_anchor_distance_permille"] = max(
                        result["max_anchor_distance_permille"], abs(rank - anchor))
                used.add(key)
                previous[seat] = key
    return result
