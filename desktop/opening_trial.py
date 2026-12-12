"""Run one guarded B24 hero-selection test in an already-open owned offer."""

from time import monotonic, sleep


def solo_lobby_context(log):
    log.poll()
    if log.replaying or log.current is not None or log.network.status not in ('unknown', 'closed'):
        return None
    return log.stream, log.state.generation, log.network.match, log.network.setup_at, log.network.status


def queue_solo(window, log, ocr, transport, journal, allowed):
    """Use two lobby reads and one unchanged Start control for a single queue input."""
    import numpy as np
    from PIL import ImageGrab

    from geometry import FrameProof, Gesture
    from lobby_screen import solo_start, visible_text
    from window_driver import WindowsGestureDriver

    viewport = window.current()
    idle = solo_lobby_context(log)
    if viewport is None or idle is None or not allowed():
        return 'solo_lobby_not_idle', None
    origin = viewport['origin']
    size = viewport['width'], viewport['height']
    x, y = origin

    def capture():
        if window.current() != viewport or not window.clear_for_capture(viewport):
            return None
        with window.physical_coordinates() as physical:
            if not physical:
                return None
            image = ImageGrab.grab(bbox=(x, y, x + size[0], y + size[1]), all_screens=True).convert('RGB')
        return image if image.size == size and window.current() == viewport else None

    first = capture()
    controls = solo_start(visible_text(first, ocr)) if first is not None else None
    if controls is None:
        return 'solo_start_control_not_visible', None
    second = capture()
    again = solo_start(visible_text(second, ocr)) if second is not None else None
    if again is None or any(abs(a - b) > .004 for key in controls for a, b in zip(controls[key], again[key], strict=True)):
        return 'solo_start_control_moved', None
    sx, sy = (round(value * pixels) for value, pixels in zip(again['start'], size, strict=True))
    dx, dy = round(size[0] * .031), round(size[1] * .019)
    patch = sx - dx, sy - dy, sx + dx, sy + dy

    def glyphs(image):
        rgb = np.asarray(image, dtype=np.int16)
        low = rgb.min(2)
        return (low >= 155) & (rgb.max(2) - low < 60)

    expected = glyphs(second.crop(patch))
    global_patch = x + patch[0], y + patch[1], x + patch[2], y + patch[3]

    def same_button(_):
        if not allowed() or solo_lobby_context(log) != idle or not window.clear_for_capture(viewport):
            return False
        sample = ImageGrab.grab(bbox=global_patch, all_screens=True).convert('RGB')
        recent = glyphs(sample)
        if recent.shape != expected.shape:
            return False
        common = (expected & recent).sum()
        either = (expected | recent).sum()
        return bool(either and common / either >= .70)

    frame = FrameProof(viewport['window'], getattr(log, 'client_build', '258741').split('.')[-1], idle[0], 'solo-lobby', idle[1], 0, monotonic(), size, {},
                       origin=origin, process_id=viewport['process_id'], dpi=viewport['dpi'])
    journal.write('queue_intent', point=(sx, sy), prior_generation=idle[1])
    sent = WindowsGestureDriver(window, transport, same_button).dispatch(Gesture(frame, 'click', (sx, sy)))
    journal.write('queue_input', dispatched=sent)
    return ('waiting_for_match', idle) if sent else ('queue_guard_stopped_before_input', None)


def opening_trial(control, capture, ocr, *, expected=None, timeout=45, clock=monotonic, wait=sleep, stopped=lambda: False,
                  allow_new=lambda: True):
    from hero_screen import HeroOpening
    from hero_selection import owned_hero_offer
    from legacy_protocol.model import Phase
    from transactions import Result

    log = control.log
    initial = log.capture_binding()
    if initial is None or log.current is None or not owned_hero_offer(log.current):
        return {'status': 'opening_not_available'}
    scope = initial.stream, initial.match, initial.game_id, initial.build
    if expected is not None and (initial.sample_key, initial.game_id, initial.build) != (
            expected.sample_key, expected.game_id, expected.build):
        return {'status': 'opening_scope_changed', 'receipt_pending': False}
    if control.controller.pending is not None:
        return {'status': 'opening_receipt_already_pending', 'receipt_pending': True}
    deadline = clock() + timeout
    opening = None
    verified_source = None
    observed_change = None

    while not stopped() and clock() < deadline:
        binding = log.capture_binding()
        current = log.current
        if binding is not None and (binding.stream, binding.match, binding.game_id, binding.build) != scope:
            return {'status': 'opening_scope_changed', 'receipt_pending': control.controller.pending is not None}
        if verified_source is not None:
            if current is not None and current.phase == Phase.RECRUIT and current.turn == 1 and current.hero is not None:
                if current.hero.entity_id != verified_source:
                    return {'status': 'different_local_hero', 'expected': verified_source, 'actual': current.hero.entity_id}
                return {'status': 'opening_confirmed', 'hero_entity': verified_source, 'turn': 1, 'cursor': current.log_position}
            wait(.05)
            continue

        pending = control.controller.pending
        if pending is not None and not pending.awaiting_confirmation:
            result = control.observe_pending()
            if result.result in (Result.CONFIRMED, Result.PROCESSED):
                verified_source = pending.transaction.action.source
                # The other players can still be selecting. This second
                # deadline only waits for the first recruit hero identity.
                deadline = clock() + timeout
            elif result.result in (Result.DEVIATED, Result.STALE, Result.RETIRED):
                return {'status': 'opening_receipt_conflict', 'reason': result.detail, 'receipt_pending': control.controller.pending is not None}
            wait(.05)
            continue
        if current is not None and not owned_hero_offer(current):
            return {'status': 'opening_offer_closed', 'receipt_pending': pending is not None}
        if binding is None or current is None:
            wait(.05)
            continue
        if binding.request != initial.request or binding.choices != initial.choices:
            return {'status': 'opening_offer_changed', 'receipt_pending': pending is not None}

        screen, reason = capture(binding)
        if screen is None:
            observed_change = reason
            wait(.05)
            continue
        try:
            if pending is not None:
                frame = opening.portraits.confirmation_frame(screen, current)
                expected = pending.transaction.action.source
                if frame.selected != (expected,):
                    return {'status': 'selected_hero_mismatch', 'expected': expected, 'actual': list(frame.selected),
                            'receipt_pending': True}
                if not stopped() and clock() < deadline:
                    result = control.step(frame, foreground=frame.window)
                    observed_change = result.detail
            elif opening is None:
                opening = HeroOpening.read(screen, current, ocr, clock=clock)
            else:
                frame, inputs = opening.selection_inputs(screen, current)
                if not stopped() and allow_new() and clock() < deadline:
                    result = control.step(frame, **inputs)
                    observed_change = result.detail
        except ValueError as error:
            observed_change = str(error)
            if pending is None:
                opening = None
        wait(.05)

    return {'status': 'opening_stopped' if stopped() else 'opening_timeout',
            'receipt_pending': control.controller.pending is not None, 'last_screen_wait': observed_change}
