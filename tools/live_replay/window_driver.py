"""Send an already-proven gesture only to its original physical Windows viewport."""

from time import monotonic, sleep

from legacy_protocol.native_input import WindowsInput


class WindowsGestureDriver:
    def __init__(self, window, transport, authorize, *, clock=monotonic, wait=sleep, grab=None):
        self.window = window
        self.transport = transport
        self.authorize = authorize
        self.clock = clock
        self.wait = wait
        self.grab = grab

    @classmethod
    def with_native_transport(cls, window, audit, authorize):
        return cls(window, WindowsInput(audit), authorize)

    def viewport_matches(self, frame):
        actual = self.window.current()
        return (actual is not None and actual["physical_pixels"] and actual["foreground"]
                and actual["window"] == frame.window and actual["origin"] == frame.origin
                and (frame.process_id is None or actual.get("process_id") == frame.process_id)
                and (frame.dpi is None or actual.get("dpi") == frame.dpi)
                and (actual["width"], actual["height"]) == frame.viewport)

    def dispatch(self, gesture):
        """False proves nothing was pressed. True still needs a game receipt."""
        if gesture.kind == "wait":
            return True
        with self.window.physical_coordinates() as physical:
            return self._dispatch(gesture) if physical else False

    def unchanged_at_press(self, gesture):
        if not gesture.press_samples:
            return True
        regions = tuple(sample.region for sample in gesture.press_samples)
        x, y = min(r.x for r in regions), min(r.y for r in regions)
        right, bottom = max(r.x + r.width for r in regions), max(r.y + r.height for r in regions)
        if any(not r.within(*gesture.frame.viewport) for r in regions):
            return False
        dx, dy = gesture.frame.origin
        try:
            grab = self.grab
            if grab is None:
                from PIL import ImageGrab

                grab = ImageGrab.grab
            pixels = grab(bbox=(dx + x, dy + y, dx + right, dy + bottom), all_screens=True)
        except (ImportError, OSError):
            return False
        return (pixels.size == (right - x, bottom - y)
                and all(sample.matches(pixels, (x, y)) for sample in gesture.press_samples))

    def _dispatch(self, gesture):
        frame = gesture.frame
        if frame.origin is None or gesture.kind not in ("click", "select", "confirm", "drag"):
            return False
        points = (gesture.start, gesture.end) if gesture.kind == "drag" else (gesture.start,)
        if any(point is None or not (0 <= point[0] < frame.viewport[0] and 0 <= point[1] < frame.viewport[1])
               for point in points):
            return False
        screen = [(frame.origin[0] + x, frame.origin[1] + y) for x, y in points]

        def ready():
            return (self.viewport_matches(frame) and all(self.window.owns_point(frame.window, p) for p in screen)
                    and not self.transport.pressed(1) and not self.transport.pressed(2)
                    and self.authorize(frame) and 0 <= self.clock() - frame.observed_at <= .35)

        if not ready():
            return False
        self.transport.move(*screen[0])
        if gesture.kind == "drag" or gesture.press_samples:
            self.wait(.06)
        else:
            # The cursor may already have reached a simple button after SendInput.
            # Only wait for a queued move, keeping the capture and log proof fresh.
            for _ in range(4):
                if self.window.cursor() == screen[0]:
                    break
                self.wait(.004)
        if not ready() or self.window.cursor() != screen[0]:
            return False
        if gesture.press_samples and (not self.unchanged_at_press(gesture)
                                      or not ready() or self.window.cursor() != screen[0]):
            return False

        # Timings start from the archived live executor. Visual readiness after
        # release comes from the next observation and transaction, not a sleep.
        try:
            self.transport.button(True)
            self.wait(.07)
            if not self.viewport_matches(frame) or self.window.cursor() != screen[0]:
                raise RuntimeError("Client moved after the press; game result is unresolved")
            if len(screen) == 2:
                start, finish = screen
                for step in range(1, 13):
                    point = tuple(round(a + (b - a) * step / 12) for a, b in zip(start, finish))
                    if not self.window.owns_point(frame.window, point):
                        raise RuntimeError("Client lost ownership during drag; game result is unresolved")
                    self.transport.move(*point)
                    self.wait(.008)
            if (not self.viewport_matches(frame) or not self.window.owns_point(frame.window, screen[-1])
                    or self.window.cursor() != screen[-1]):
                raise RuntimeError("Client moved or was obscured after input; game result is unresolved")
        finally:
            if self.transport.mouse_down:
                self.transport.button(False)
        # Return after release. The controller holds the transaction until a
        # fresh paired frame and game receipt allow the next action.
        return True
