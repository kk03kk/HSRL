"""Regression tests for a visible hero offer and a consumed free activation."""

import gzip
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
MATCH = ROOT / "runs/live/client/artifacts/runs/20261206-070057-895412/match-0001"


def decisions():
    path = MATCH / "decisions-full.jsonl.gz"
    if not path.is_file():
        pytest.skip("private client match is not installed")
    with gzip.open(path) as stream:
        return [row for line in stream if "snapshot" in (row := json.loads(line))]


def test_holmes_reward_closes_the_original_activation(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "desktop"))
    from legacy_client.live.contracts import Binding, Decision
    from legacy_client.live.controller import Controller
    from legacy_client.live.logs import LogReader
    from legacy_client.live.verification import verify

    rows = decisions()
    overdue = json.loads((MATCH / "overdue/1.json").read_bytes())
    before = next(
        r["snapshot"] for r in rows if r["decision"]["stamp"] == overdue["decision"]["stamp"]
    )
    binding = SimpleNamespace(**overdue["decision"]["binding"])
    chosen = next(r for r in rows if r["decision"]["binding"].get("choice_id") == 6)
    child = SimpleNamespace(binding=SimpleNamespace(**chosen["decision"]["binding"]))
    reader = LogReader(MATCH)
    reader.state.balanced_async_blocks = True
    raw = next((MATCH / "session-archives").glob("*/raw/*/Power.log"))
    anchor = raw.stat().st_mtime
    with raw.open(encoding="utf-8-sig") as stream:
        for line in stream:
            reader.feed(line.rstrip("\r\n"), anchor=anchor)
            if reader.state.power_lines == 69467:
                break
    client = reader.state.observe().to_dict()
    client["choice_sends"] = dict(reader.choice_sends)
    after = {"game_id": before["game_id"], "revision": client["revision"], "client": client}
    assert (
        verify(
            child, chosen["snapshot"], after, require_playback=False, allow_options_boundary=True
        )
        == "applied"
    )
    receipt = next(
        r
        for r in client["resolutions"]
        if r["source"] == binding.source and r["kind"] == "activate"
    )
    assert binding.option_id == 5 and receipt["submission"]["option_id"] == 4
    assert (4305, "BG36_521") in [
        (c["entity_id"], c["card_id"]) for c in receipt["post_state"]["hand"]
    ]

    def outcome(r, pre=before):
        scoped = dict(after, client=dict(client, resolutions=[r]))
        return verify(
            SimpleNamespace(binding=binding),
            pre,
            scoped,
            require_playback=False,
            allow_options_boundary=True,
        )

    assert outcome(receipt) == "applied"
    miss = deepcopy(receipt)
    miss["post_state"]["hand"] = before["client"]["hand"]
    assert outcome(miss) == "applied"
    assert outcome(dict(receipt, entity_changes=[])) == "pending"
    assert outcome(receipt, dict(before, options=[])) == "pending"
    for key, value in (
        ("source", binding.source + 1),
        ("owner", -1),
        ("target", 1),
        ("option_id", 99),
    ):
        assert (
            outcome(dict(receipt, submission=dict(receipt["submission"], **{key: value})))
            == "pending"
        )

    # Follow the actual child-to-parent controller path without a mouse backend.
    controller = Controller(
        SimpleNamespace(action_profile="37.2-hsrl"), None, None, tmp_path, practical=True
    )
    controller.parents.append(
        {
            "decision": deepcopy(overdue["decision"]),
            "before": before,
            "target_sent": False,
            "branch_sent": False,
            "confirm_sent": False,
        }
    )
    choice = dict(chosen["decision"], binding=Binding(**chosen["decision"]["binding"]))
    controller.pending = (Decision(**choice), chosen["snapshot"], controller.clock())
    assert controller.poll_pending(after) == "applied"
    assert controller.pending[0].binding.source == binding.source
    assert controller.poll_pending(after) == "applied"
    assert controller.pending is None and controller.poll_pending(after) is None


def test_hero_click_uses_one_unhovered_frame_and_an_owned_offer(monkeypatch):
    from PIL import Image

    monkeypatch.syspath_prepend(str(ROOT / "desktop"))
    from legacy_client.live.contracts import Blocked
    from legacy_client.live.frame_gate import FrameGate

    first = decisions()[0]
    snapshot = first["snapshot"]
    binding = SimpleNamespace(**first["decision"]["binding"])
    profile = json.loads((ROOT / "desktop/legacy_client/258741.json").read_bytes())
    window = SimpleNamespace(token=lambda: "window", dpi=profile["dpi"])
    evidence = MATCH / "visual-evidence"
    with (
        Image.open(evidence / "dispatch/1.jpg") as visible,
        Image.open(evidence / "01.jpg") as waiting,
    ):
        backend = SimpleNamespace(
            timing=SimpleNamespace(name="rapid-v1"), capture=lambda: (visible, window)
        )
        gate = FrameGate(backend, profile)
        result, _ = gate.observe(snapshot, binding=binding, revalidate=True)
        assert gate.captures == 1
        assert (
            result["hero_choice_hit"]
            == gate.geometry.locations(snapshot)[0][f"entity:{binding.source}"]
        )
        assert result["admitted"] and not result["confirm_enabled"]
        # Confirmation still needs the intended portrait. Hold the captured
        # request fixed and vary only the selected slot on the rendered row.
        from legacy_client.live import hero_ui

        observed = result["hero_ui"]
        pos = next(
            i
            for i, c in enumerate(snapshot["client"]["choices"])
            if c["entity_id"] == binding.source
        )
        pending = (SimpleNamespace(binding=binding), snapshot, 0)
        with monkeypatch.context() as patch:
            for index in ((pos + 1) % 4, pos):
                proof = dict(observed, selected_index=index, button_enabled=True)
                patch.setattr(hero_ui, "inspect", lambda *_, value=proof: value)
                current, _ = gate.observe(snapshot, pending, binding, revalidate=True)
                assert current["confirm_enabled"] == (index == pos)
                if index == pos:
                    assert (
                        current["hero_choice_hit"]
                        == gate.geometry.locations(snapshot)[0]["control:confirm"]
                    )
        latest = dict(
            snapshot["client"], choice_sends={str(binding.choice_id): [binding.source, 400]}
        )
        with pytest.raises(Blocked, match="authorized"):
            gate.observe(dict(snapshot, client=latest), binding=binding, revalidate=True)
        backend.capture = lambda: (waiting, window)
        with pytest.raises(Blocked, match="visible hero row"):
            gate.observe(snapshot, binding=binding, revalidate=True)


def test_hero_driver_presses_before_hover_can_hide_the_row(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "desktop"))
    from legacy_client.live.timing import FAST
    from legacy_client.live.windows import NativeBackend

    backend = NativeBackend.__new__(NativeBackend)
    backend.window = lambda: SimpleNamespace(
        hwnd=1, rect=(0, 0, 2560, 1600), token=lambda: "window"
    )
    backend.stopped = lambda: False
    backend.u = SimpleNamespace(
        GetAsyncKeyState=lambda _: 0, GetAncestor=lambda *_: 1, WindowFromPoint=lambda _: 1
    )
    backend._check = lambda _: None
    backend.clock = lambda: 1.0
    backend.sleep = lambda _: None
    backend.timing = FAST
    backend.deferred_park = None
    backend.pointer_ready_at = 0.0
    backend.held = False
    sent = []
    backend.pre_press = lambda _: sent.append("authorize")
    backend._event = lambda flags, *args, **kwargs: sent.append(flags)
    hit = (0.406, 0.395)
    snapshot = {"visual": {"window_token": "window", "hero_choice_hit": hit}}
    backend.execute([("click", hit), ("move_pointer", (0.96, 0.91))], snapshot)
    assert sent[:4] == ["authorize", 0, 2, 4]
