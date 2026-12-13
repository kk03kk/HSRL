"""Check eligibility without input by default. --one runs one supervised desktop trial."""
import argparse
import ctypes
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "runs/autonomy"
sys.path[:0] = [str(ROOT / "desktop"), str(ROOT / "tools/live_replay")]


def stop_requested():
    # Only the autonomous entry point uses this opt-in. A fresh checkout is closed.
    return (not (STATE / "ALLOW-LIVE").is_file()
            or any((STATE / f).exists() for f in ("PAUSE", "STOP-LIVE")))


def lobby_ok(rows):
    from legacy_client.live.lobby import start_button, trusted_rows
    if any(word in r["text"] for r in rows for word in ("双人", "组队", "队友", "邀请", "观战")):
        return False
    return bool(start_button(trusted_rows(rows)))


def eligible(client, game_dir):
    if stop_requested():
        return None, "paused"
    snap = client.current()
    if not snap or not snap["foreground"] or not client.clear_for_capture(snap):
        return None, "client not clear in foreground"
    from live_session import RELEASE
    sys.path.insert(0, str(RELEASE / "ocr-site"))
    from PIL import ImageGrab
    from legacy_client.live.startup import lobby_context, lobby_ocr_rows, recent_matchmaking
    from legacy_client.live.logs import LogReader
    from legacy_client.live.vision import OCR
    reader = LogReader(game_dir)
    reader.start_latest = True
    ocr = OCR()
    for _ in range(2):
        ctx = lobby_context(reader, game_dir)
        if (ctx["active"] or ctx["rebuilding"] or recent_matchmaking(ctx)
                or not (ctx["completed"] or ctx["power_status"] == "awaiting_first_game")):
            return None, "no verified idle session"
        if client.current() != snap or not client.clear_for_capture(snap):
            return None, "window changed"
        x, y = snap["origin"]
        with client.physical_coordinates() as physical:
            if not physical:
                return None, "DPI context unavailable"
            frame = ImageGrab.grab((x, y, x + snap["width"], y + snap["height"]), all_screens=True)
        if not lobby_ok(lobby_ocr_rows(ocr, frame)):
            return None, "lobby not verified"
        time.sleep(.3)
    if (stop_requested() or client.current() != snap
            or not client.clear_for_capture(snap)):
        return None, "interrupted"
    return snap, "eligible"


def supervise(client, snap, runner, done, deadline, record, *, clock=time.monotonic,
              escape=lambda: bool(ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8000)):
    """Keep the existing controller and pending receipts alive across focus changes."""
    lost = clear_since = missing_since = None
    attempts = 0
    last_attempt = float("-inf")

    def stop_reason():
        if stop_requested():
            return "permission_or_pause"
        if escape():
            return "escape"
        if clock() >= deadline:
            return "deadline"
        return None

    def stop(reason):
        runner.stop.set()
        record("stop", reason=reason)

    while not done.wait(.1):
        reason = stop_reason()
        if reason:
            return stop(reason)
        current = client.current()
        now = clock()
        if current:
            missing_since = None
        elif missing_since is None:
            missing_since = now
        if current and any(current[k] != snap[k] for k in ("window", "process_id")):
            return stop("client_replaced")
        if current == snap and lost is None:
            continue
        if lost is None:
            runner.pause.set()
            lost = now
            attempts = 0
            record("pause", reason=("window_missing" if not current else
                                    "focus_lost" if not current["foreground"] else "geometry_changed"))
        if current == snap and client.clear_for_capture(current):
            if clear_since is None:
                clear_since = now
            elif now - clear_since >= .3:
                reason = stop_reason()
                if reason:
                    return stop(reason)
                runner.pause.clear()
                record("resume", seconds=round(now-lost, 3))
                lost = clear_since = None
            continue
        clear_since = None
        if missing_since is not None and now - missing_since >= 15:
            return stop("window_missing")
        # A brief taskbar popup often goes away on its own. Limit focus requests
        # across repeated interruptions, and never start a second controller.
        if (current and not current["foreground"] and attempts < 2
                and now - lost >= 1 and now - last_attempt >= 6):
            if done.is_set():
                return
            reason = stop_reason()
            if reason:
                return stop(reason)
            last_attempt = now
            attempts += 1
            restored = client.activate(expected=snap)
            record("refocus", attempt=attempts, foreground=bool(restored))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one", action="store_true")
    args = parser.parse_args()
    if stop_requested():
        print("Live testing disabled or paused")
        return
    from hsrl_live import ClientWindow, GAME_DIR, Runner, OfficialDeployment, installation_build
    from client_match import play
    spec = json.loads((ROOT / "deploy/37.2.2-direct-v1.json").read_bytes())["windows_research"]
    deployment = OfficialDeployment.open()
    name = deployment.default_model()
    if (name != spec["model"] or deployment.model_spec(name)["sha256"] != spec["policy_sha256"]
            or installation_build(GAME_DIR) != spec["client"]):
        raise RuntimeError("desktop package not registered")
    client = ClientWindow(GAME_DIR)
    snap, reason = eligible(client, GAME_DIR)
    print(reason, flush=True)
    if not snap or not args.one:
        return
    STATE.mkdir(exist_ok=True, parents=True)
    claim = STATE / "trial-active.json"
    runner = Runner(None, deployment)
    done = threading.Event()
    deadline = time.monotonic() + 2700
    started = time.time()
    events = STATE / f"trial-{time.time_ns()}.jsonl"

    def record(event, **fields):
        with events.open("a", encoding="utf8") as stream:
            print(json.dumps(dict(at=time.time(), event=event, **fields)), file=stream)

    def watch():
        try:
            supervise(client, snap, runner, done, deadline, record)
        except Exception as exc:
            runner.stop.set()
            record("stop", reason="watcher_error", error=type(exc).__name__)
            raise

    with claim.open("x", encoding="utf8") as stream:
        json.dump(dict(model=name, start=started, events=events.name), stream)
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        if client.current() != snap or stop_requested() or not client.clear_for_capture(snap):
            record("stop", reason="preflight_changed")
            return
        print(play(runner, GAME_DIR, name, 1, no_auto_focus=True))
        if runner.stop.is_set():
            raise RuntimeError(f"trial interrupted, check {events.name} and client receipts")
        record("completed")
    finally:
        done.set()
        watcher.join()
        claim.rename(STATE / f"trial-{time.time_ns()}.json")


if __name__ == "__main__":
    main()
