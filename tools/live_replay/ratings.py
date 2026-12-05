"""Public CN solo leaderboard snapshots and conservative local matching."""

from collections import defaultdict
from dataclasses import dataclass
import json
import re
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen


CN_ENDPOINT = "https://webapi.blizzard.cn/hs-rank-api-server/api/game/ranks"
MAX_CACHE_AGE_SECONDS = 3600


@dataclass(frozen=True)
class Rank:
    name: str
    score: int
    position: int


@dataclass(frozen=True)
class Snapshot:
    season_id: int
    rows: tuple[Rank, ...]
    fetched_at: float

    def match(self, visible_names, *, season_id, now):
        answers = dict.fromkeys(visible_names)
        if season_id != self.season_id or not 0 <= now - self.fetched_at <= MAX_CACHE_AGE_SECONDS:
            return answers
        public_names = defaultdict(list)
        lobby_names = defaultdict(list)
        for row in self.rows:
            public_names[nickname(row.name)].append(row)
        for seat, name in visible_names.items():
            if name:
                lobby_names[nickname(name)].append(seat)
        for name, seats in lobby_names.items():
            public = public_names.get(name, ())
            if name and len(seats) == len(public) == 1:
                answers[seats[0]] = public[0]
        return answers


def nickname(value):
    # The public CN page drops the numeric BattleTag suffix. Preserve every
    # remaining character and reject names with competing visible matches.
    return re.sub(r"#\d+$", "", value.strip())


def read_page(season_id, page):
    if type(season_id) is not int or season_id < 1 or type(page) is not int or page < 1:
        raise ValueError("Provide a verified ladder season ID and a positive page")
    query = urlencode({"page": page, "mode_name": "battlegrounds", "season_id": season_id})
    request = Request(f"{CN_ENDPOINT}?{query}", headers={"Accept": "application/json"})
    with urlopen(request, timeout=10) as response:
        payload = json.loads(response.read(1024 * 1024))
    if payload.get("code") != 0 or not isinstance(payload.get("data"), dict):
        raise ValueError("CN solo leaderboard did not return a published page")
    body = payload["data"]
    rows = tuple(Rank(row["battle_tag"], row["score"], row["position"]) for row in body["list"])
    if any(not row.name or type(row.score) is not int or type(row.position) is not int or row.position < 1
           for row in rows):
        raise ValueError("CN solo leaderboard row has an invalid public rating")
    return rows, int(body["total"])


def read_snapshot(season_id):
    first, total = read_page(season_id, 1)
    rows = list(first)
    if not rows and total:
        raise ValueError("CN ranked page was empty despite a nonzero roster")
    if rows:
        for page in range(2, (total + len(first) - 1) // len(first) + 1):
            data, page_total = read_page(season_id, page)
            if page_total != total:
                raise ValueError("CN ranked roster changed during the snapshot")
            rows.extend(data)
    if len(rows) != total or [row.position for row in rows] != list(range(1, total + 1)):
        raise ValueError("CN ranked pages do not form a complete ordered snapshot")
    return Snapshot(season_id, tuple(rows), time.time())
