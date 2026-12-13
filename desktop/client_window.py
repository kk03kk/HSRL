"""Read the identity and client bounds of this installation's visible window."""

from contextlib import contextmanager
import ctypes as c
from ctypes import wintypes as w
from pathlib import Path
import re
from time import sleep


GAME_TITLES = {"Hearthstone", "炉石传说", "爐石戰記"}
GW_HWNDPREV = 3
DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14


def installation_build(game_dir):
    try:
        with (game_dir / ".product.db").open("rb") as metadata:
            content = metadata.read(8 * 1024 * 1024)
    except OSError:
        return None
    versions = set(re.findall(rb"(?<!\d)37\.\d+\.\d+\.\d{5,}(?!\d)", content))
    return next(iter(versions)).decode("ascii") if len(versions) == 1 else None


def is_hdt_overlay(title, image, style):
    # WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE.
    required = 0x80000 | 0x20 | 0x08000000
    return (title == "HearthstoneOverlay" and image is not None
            and image.name.casefold() == "hearthstonedecktracker.exe"
            and style & required == required)


class ClientWindow:
    def __init__(self, game_dir):
        self.game_path = game_dir.resolve() / "Hearthstone.exe"
        self.user = c.WinDLL("user32", use_last_error=True)
        self.kernel = c.WinDLL("kernel32", use_last_error=True)
        self.dwm = c.WinDLL("dwmapi", use_last_error=True)
        self.callback = c.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
        self.user.EnumWindows.argtypes = (self.callback, w.LPARAM)
        self.user.EnumWindows.restype = w.BOOL
        self.user.IsWindowVisible.argtypes = (w.HWND,)
        self.user.IsWindowVisible.restype = w.BOOL
        self.user.IsIconic.argtypes = (w.HWND,)
        self.user.IsIconic.restype = w.BOOL
        self.user.GetWindow.argtypes = (w.HWND, w.UINT)
        self.user.GetWindow.restype = w.HWND
        self.user.GetWindowLongW.argtypes = (w.HWND, c.c_int)
        self.user.GetWindowLongW.restype = w.LONG
        self.user.GetWindowRect.argtypes = (w.HWND, c.POINTER(w.RECT))
        self.user.GetWindowRect.restype = w.BOOL
        self.user.GetWindowTextW.argtypes = (w.HWND, w.LPWSTR, c.c_int)
        self.user.GetWindowTextW.restype = c.c_int
        self.user.GetWindowThreadProcessId.argtypes = (w.HWND, c.POINTER(w.DWORD))
        self.user.GetWindowThreadProcessId.restype = w.DWORD
        self.user.GetClientRect.argtypes = (w.HWND, c.POINTER(w.RECT))
        self.user.GetClientRect.restype = w.BOOL
        self.user.ClientToScreen.argtypes = (w.HWND, c.POINTER(w.POINT))
        self.user.ClientToScreen.restype = w.BOOL
        self.user.SetThreadDpiAwarenessContext.argtypes = (w.HANDLE,)
        self.user.SetThreadDpiAwarenessContext.restype = w.HANDLE
        self.user.GetForegroundWindow.restype = w.HWND
        self.user.SetForegroundWindow.argtypes = (w.HWND,)
        self.user.SetForegroundWindow.restype = w.BOOL
        self.user.ShowWindow.argtypes = (w.HWND, c.c_int)
        self.user.ShowWindow.restype = w.BOOL
        self.user.BringWindowToTop.argtypes = (w.HWND,)
        self.user.BringWindowToTop.restype = w.BOOL
        self.user.WindowFromPoint.argtypes = (w.POINT,)
        self.user.WindowFromPoint.restype = w.HWND
        self.user.GetAncestor.argtypes = (w.HWND, w.UINT)
        self.user.GetAncestor.restype = w.HWND
        self.user.GetCursorPos.argtypes = (c.POINTER(w.POINT),)
        self.user.GetCursorPos.restype = w.BOOL
        self.user.GetDpiForWindow.argtypes = (w.HWND,)
        self.user.GetDpiForWindow.restype = w.UINT
        self.kernel.OpenProcess.argtypes = (w.DWORD, w.BOOL, w.DWORD)
        self.kernel.OpenProcess.restype = w.HANDLE
        self.kernel.QueryFullProcessImageNameW.argtypes = (w.HANDLE, w.DWORD, w.LPWSTR, c.POINTER(w.DWORD))
        self.kernel.QueryFullProcessImageNameW.restype = w.BOOL
        self.kernel.CloseHandle.argtypes = (w.HANDLE,)
        self.kernel.CloseHandle.restype = w.BOOL
        self.dwm.DwmGetWindowAttribute.argtypes = (w.HWND, w.DWORD, c.c_void_p, w.DWORD)
        self.dwm.DwmGetWindowAttribute.restype = c.c_long

    def process_image(self, pid):
        handle = self.kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return None
        try:
            path = c.create_unicode_buffer(32768)
            length = w.DWORD(len(path))
            if self.kernel.QueryFullProcessImageNameW(handle, 0, path, c.byref(length)):
                return Path(path.value)
            return None
        finally:
            self.kernel.CloseHandle(handle)

    def owns_point(self, window, point):
        with self.physical_coordinates() as physical:
            if not physical:
                return False
            owner = self.user.WindowFromPoint(w.POINT(*point))
            return self.user.GetForegroundWindow() == window and owner and self.user.GetAncestor(owner, 2) == window

    def cursor(self):
        with self.physical_coordinates() as physical:
            point = w.POINT()
            return (point.x, point.y) if physical and self.user.GetCursorPos(c.byref(point)) else None

    def activate(self, *, expected=None):
        """Request focus only for the uniquely verified, already running client."""
        before = self.current()
        if before is None or (expected is not None and any(
                before[k] != expected[k] for k in ("window", "process_id"))):
            return None
        if before['foreground']:
            return before
        handle = before['window']
        self.user.ShowWindow(handle, 9)  # SW_RESTORE, as in the existing HSAI startup.
        for _ in range(3):
            self.user.BringWindowToTop(handle)
            self.user.SetForegroundWindow(handle)
            sleep(.05)
            after = self.current()
            if after is None or (after['window'], after['process_id']) != (handle, before['process_id']):
                return None
            if after['foreground']:
                return after
        return None

    def _passive_tracker(self, hwnd):
        title = c.create_unicode_buffer(128)
        self.user.GetWindowTextW(hwnd, title, len(title))
        if title.value != "HearthstoneOverlay":
            return False
        pid = w.DWORD()
        self.user.GetWindowThreadProcessId(hwnd, c.byref(pid))
        return is_hdt_overlay(title.value, self.process_image(pid.value),
                              self.user.GetWindowLongW(hwnd, -20))

    def has_covering_window(self, snapshot):
        """Check top-level overlaps, including nonactivating topmost windows."""
        window = snapshot["window"]
        left, top = snapshot["origin"]
        right, bottom = left + snapshot["width"], top + snapshot["height"]
        with self.physical_coordinates() as physical:
            if not physical or not snapshot["physical_pixels"]:
                return True
            seen = {window}
            above = self.user.GetWindow(window, GW_HWNDPREV)
            while above:
                if above in seen or len(seen) >= 512:
                    return True
                seen.add(above)
                if self.user.IsWindowVisible(above) and not self.user.IsIconic(above):
                    cloaked = w.DWORD()
                    self.dwm.DwmGetWindowAttribute(above, DWMWA_CLOAKED, c.byref(cloaked), c.sizeof(cloaked))
                    if not cloaked.value:
                        bounds = w.RECT()
                        if (self.dwm.DwmGetWindowAttribute(above, DWMWA_EXTENDED_FRAME_BOUNDS,
                                                           c.byref(bounds), c.sizeof(bounds)) != 0
                                and not self.user.GetWindowRect(above, c.byref(bounds))):
                            return True
                        if (left < bounds.right and bounds.left < right and top < bounds.bottom
                                and bounds.top < bottom and not self._passive_tracker(above)):
                            return True
                above = self.user.GetWindow(above, GW_HWNDPREV)
            return False

    def clear_for_capture(self, snapshot):
        window = snapshot["window"]
        left, top = snapshot["origin"]
        right, bottom = left + snapshot["width"], top + snapshot["height"]
        return (snapshot["foreground"] and self.user.GetForegroundWindow() == window
                and not self.user.IsIconic(window) and not self.has_covering_window(snapshot)
                and all(self.owns_point(window, point) for point in (
                (left, top), (right - 1, top), (left, bottom - 1), (right - 1, bottom - 1),
                ((left + right) // 2, (top + bottom) // 2),
            )))

    @contextmanager
    def physical_coordinates(self):
        previous_context = self.user.SetThreadDpiAwarenessContext(c.c_void_p(-4))
        try:
            yield bool(previous_context)
        finally:
            if previous_context:
                self.user.SetThreadDpiAwarenessContext(previous_context)

    def current(self):
        matches = []

        @self.callback
        def consider(window, _data):
            if self.user.IsWindowVisible(window):
                title = c.create_unicode_buffer(128)
                self.user.GetWindowTextW(window, title, len(title))
                if title.value in GAME_TITLES:
                    pid = w.DWORD()
                    self.user.GetWindowThreadProcessId(window, c.byref(pid))
                    if self.process_image(pid.value) == self.game_path:
                        matches.append((window, pid.value))
            return True

        if not self.user.EnumWindows(consider, 0) or len(matches) != 1:
            return None
        window, pid = matches[0]
        area = w.RECT()
        origin = w.POINT()
        with self.physical_coordinates() as physical:
            if (not self.user.GetClientRect(window, c.byref(area)) or area.right <= 0 or area.bottom <= 0
                    or not self.user.ClientToScreen(window, c.byref(origin))):
                return None
        return {"window": window, "process_id": pid, "width": area.right, "height": area.bottom,
                "origin": (origin.x, origin.y), "physical_pixels": physical,
                "dpi": self.user.GetDpiForWindow(window), "foreground": self.user.GetForegroundWindow() == window}
