"""Read real Windows sessions without opening the heavy action ledger on startup."""
from dataclasses import dataclass
from datetime import datetime
import gzip
import json
from pathlib import Path


def read_record(path):
    try:
        value = json.loads(path.read_bytes())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


@dataclass(frozen=True)
class Match:
    folder: Path
    started: float
    model: str
    placement: int | None
    terminal: bool
    last_turn: int | None
    game_id: str | None
    accepted: bool | None = None

    @property
    def date(self):
        return datetime.fromtimestamp(self.started).strftime("%m-%d  %H:%M")


def matches(root):
    rows = []
    finished = {}
    for file in sorted(root.glob("*/match-*/session.json"), reverse=True):
        session = read_record(file)
        if session.get("mode") != "input" or not isinstance(session.get("started_at"), (int, float)):
            continue
        result = read_record(file.with_name("result.json"))
        if result.get("model_sha256") and result["model_sha256"] != session.get("checkpoint_sha256"):
            result = {}
        terminal = result.get("terminal") is True
        game = result.get("game_id") if terminal else None
        place = str(result.get("placement"))
        placement = int(place) if terminal and result.get("placement_source") == "stable" and place in tuple("12345678") else None
        accepted = None
        result_model = result.get("model_sha256")
        if game and placement is not None and result_model and result_model == session.get("checkpoint_sha256"):
            decision = read_record(file.with_name("acceptance.json")).get("passed")
            if isinstance(decision, bool):
                accepted = decision
        model = session.get("policy_id") or Path(session.get("checkpoint") or "").stem or "未知"
        row = Match(file.parent, session["started_at"], model, placement, terminal,
                    result.get("turn") if terminal else None, game, accepted)
        if game:
            prior = finished.get(game)
            if (prior is None or (prior.placement is None and placement is not None)
                    or (row.accepted is True and prior.accepted is not True)):
                finished[game] = row
        else:
            rows.append(row)
    return sorted([*rows, *finished.values()], key=lambda m: m.started, reverse=True)


def round_details(match, cancelled):
    summary = read_record(match.folder / "summary.json")
    turns = {int(t): {"decisions": r.get("decisions"), "tier": r.get("tier")} for t, r in
             summary.get("turns", {}).items() if str(t).isdigit() and int(t) > 0 and isinstance(r, dict)}
    events = match.folder / "events.jsonl"
    if events.is_file():
        with events.open("rb") as stream:
            for line in stream:
                if cancelled.is_set():
                    return {}
                if b'"combat_damage"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                turn, pair = event.get("from_turn"), event.get("health")
                if (event.get("event") == "combat_damage" and isinstance(turn, int)
                        and event.get("to_turn") == turn + 1 and isinstance(pair, list) and len(pair) == 2
                        and all(isinstance(h, int) for h in pair)):
                    turns.setdefault(turn, {})["hp_change"] = pair[1] - pair[0]
    # Historical files only have the previous-combat flags in the full snapshot.
    # Read these on request and keep observed positives separate from estimates.
    archive = match.folder / "decisions-full.jsonl.gz"
    if archive.is_file():
        try:
            with gzip.open(archive, "rb") as stream:
                for line in stream:
                    if cancelled.is_set():
                        return {}
                    if b'"event":"decision"' not in line[:200]:
                        continue
                    snap = json.loads(line).get("snapshot") or {}
                    turn = (snap.get("client") or {}).get("turn")
                    if not isinstance(turn, int) or turn < 2:
                        continue
                    view = snap.get("view") or {}
                    fields = view.get("global") or {}
                    estimated = (snap.get("approximation") or {}).get("fields")
                    if not isinstance(estimated, dict):
                        continue
                    unknown = view.get("unknown") or []
                    confirmed = [label for key, label in (("won_last", "胜"), ("lost_last", "负"))
                                 if fields.get(key) == 1 and f"global.{key}" not in estimated
                                 and f"global.{key}" not in unknown]
                    row = turns.setdefault(turn - 1, {})
                    damage = snap.get("previous_combat_damage_taken")
                    if isinstance(damage, int) and damage > 0:
                        row["damage"] = damage
                    if confirmed:
                        previous = row.get("outcome")
                        observed = confirmed[0] if len(confirmed) == 1 else "未确认"
                        row["outcome"] = observed if previous in (None, observed) else "未确认"
        except (EOFError, OSError, ValueError):
            pass  # A live writer may not have closed the current gzip member yet.
    if match.last_turn:
        turns.setdefault(match.last_turn, {})
    return turns
