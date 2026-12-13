from threading import Event
from types import SimpleNamespace

import pytest

from tools import live_trial


READY = dict(window=3, process_id=17, foreground=True, width=1920)
AWAY = dict(READY, foreground=False)


def simulate(monkeypatch, frames, *, revoke=None, escape=None, deadline=99, clear=True):
    runner = SimpleNamespace(stop=Event(), pause=Event())
    actions = []
    tick = -1

    def wait(_seconds):
        nonlocal tick
        tick += 1
        return tick >= len(frames)

    def activate(*, expected):
        assert runner.pause.is_set() and expected == READY
        return None

    monkeypatch.setattr(live_trial, "stop_requested", lambda: tick == revoke)
    client = SimpleNamespace(current=lambda: frames[tick], activate=activate,
                             clear_for_capture=lambda snap: clear)
    live_trial.supervise(client, READY, runner,
                         SimpleNamespace(wait=wait, is_set=lambda: False), deadline,
                         lambda event, **kw: actions.append((event, kw.get("reason"))),
                         clock=lambda: tick / 10, escape=lambda: tick == escape)
    return runner, actions


def test_focus_transient_and_long(monkeypatch):
    r, events = simulate(monkeypatch, [READY, AWAY] + [READY]*6)
    assert events == [("pause", "focus_lost"), ("resume", None)]
    assert not r.stop.is_set() and not r.pause.is_set()
    r, events = simulate(monkeypatch, [AWAY]*160 + [READY]*6)
    assert [kind for kind, _ in events] == ["pause", "refocus", "refocus", "resume"]
    assert not r.stop.is_set() and not r.pause.is_set()


@pytest.mark.parametrize("kwargs,reason", [
    (dict(revoke=10), "permission_or_pause"), (dict(escape=10), "escape"),
    (dict(deadline=1), "deadline")])
def test_stop_before_refocus(monkeypatch, kwargs, reason):
    r, events = simulate(monkeypatch, [AWAY]*20, **kwargs)
    assert r.stop.is_set() and events == [("pause", "focus_lost"), ("stop", reason)]


def test_no_replacement_or_blind_resume(monkeypatch):
    r, events = simulate(monkeypatch, [None]*2 + [READY]*6)
    assert events == [("pause", "window_missing"), ("resume", None)]
    r, events = simulate(monkeypatch, [None]*160)
    assert r.stop.is_set() and events[-1] == ("stop", "window_missing")
    r, events = simulate(monkeypatch, [AWAY]*160 + [None] + [READY]*7)
    assert not r.stop.is_set() and events[-1][0] == "resume"
    r, events = simulate(monkeypatch, [AWAY, dict(READY, process_id=999)])
    assert r.stop.is_set() and events[-1] == ("stop", "client_replaced")
    r, events = simulate(monkeypatch, [dict(READY, width=500)] + [READY]*8, clear=False)
    assert r.pause.is_set() and events == [("pause", "geometry_changed")]
