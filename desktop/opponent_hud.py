"""Non-activating Windows display for verified opponent portrait labels."""

import ctypes as c
from ctypes import wintypes as w
from time import monotonic
import tkinter as tk
from tkinter.font import Font


TRANSPARENT = "#ff00ff"
GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x20
WS_EX_TOOLWINDOW = 0x80
WS_EX_LAYERED = 0x80000
WS_EX_NOACTIVATE = 0x08000000
SWP_NOACTIVATE = 0x10
SWP_SHOWWINDOW = 0x40
MAX_AGE = .35


class OpponentHUD:
    def __init__(self, root, client, *, clock=monotonic):
        self.client = client
        self.clock = clock
        self.frame = None
        self.timer = None
        self.widget = tk.Toplevel(root, takefocus=False, bg=TRANSPARENT)
        self.widget.withdraw()
        self.widget.overrideredirect(True)
        self.widget.wm_attributes("-transparentcolor", TRANSPARENT)
        self.canvas = tk.Canvas(self.widget, highlightthickness=0, bd=0, bg=TRANSPARENT)
        self.canvas.pack(fill="both", expand=True)
        self.widget.update_idletasks()
        user = self.client.user
        user.GetWindowLongPtrW.argtypes = (w.HWND, c.c_int)
        user.GetWindowLongPtrW.restype = c.c_ssize_t
        user.SetWindowLongPtrW.argtypes = (w.HWND, c.c_int, c.c_ssize_t)
        user.SetWindowLongPtrW.restype = c.c_ssize_t
        user.SetWindowPos.argtypes = (w.HWND, w.HWND, c.c_int, c.c_int, c.c_int, c.c_int, w.UINT)
        user.SetWindowPos.restype = w.BOOL
        self.handle = user.GetAncestor(self.widget.winfo_id(), 2)
        style = user.GetWindowLongPtrW(self.handle, GWL_EXSTYLE)
        required = WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_LAYERED | WS_EX_NOACTIVATE
        user.SetWindowLongPtrW(self.handle, GWL_EXSTYLE, style | required)
        if not self.handle or user.GetWindowLongPtrW(self.handle, GWL_EXSTYLE) & required != required:
            self.widget.destroy()
            raise RuntimeError("Windows did not enable click-through and non-activation for the opponent overlay")

    def fits(self, frame):
        if frame is None or not 0 <= self.clock() - frame.observed_at <= MAX_AGE:
            return False
        target = self.client.current()
        return (target is not None and target["foreground"] and target["physical_pixels"]
                and target["window"] == frame.window and target["origin"] == frame.origin
                and (target["width"], target["height"]) == frame.viewport)

    def present(self, frame, badges):
        if not badges or not self.fits(frame):
            self.hide()
            return False
        x, y = frame.origin
        width, height = frame.viewport
        self.canvas.delete("badge")
        self.widget.deiconify()
        with self.client.physical_coordinates() as physical:
            if not physical or not self.client.user.SetWindowPos(self.handle, w.HWND(-1), x, y, width, height,
                                                                  SWP_NOACTIVATE | SWP_SHOWWINDOW):
                self.hide()
                return False
        self.widget.update_idletasks()
        if not self.fits(frame):
            self.hide()
            return False
        scale_x = self.canvas.winfo_width() / width
        scale_y = self.canvas.winfo_height() / height
        self.fonts = {}
        for badge in badges:
            area = badge.area
            left, top = area.x * scale_x, area.y * scale_y
            right, bottom = (area.x + area.width) * scale_x, (area.y + area.height) * scale_y
            fill = right - left - 8
            size = max(8, round((bottom - top) * .58))
            font = self.fonts.get(size)
            if font is None:
                font = self.fonts[size] = Font(self.widget, family="Microsoft YaHei UI", size=-size, weight="bold")
            if font.measure(badge.text) > fill:
                size = max(7, int(size * fill / font.measure(badge.text)))
                if size not in self.fonts:
                    self.fonts[size] = Font(self.widget, family="Microsoft YaHei UI", size=-size, weight="bold")
                font = self.fonts[size]
            self.canvas.create_rectangle(left, top, right, bottom, fill="#1b2733", outline="#425365", tags="badge")
            self.canvas.create_text(left + 4, (top + bottom) / 2, anchor="w", text=badge.text,
                                    fill="#fff0d8", font=font, tags="badge")
        self.frame = frame
        if self.timer is None:
            self.timer = self.widget.after(50, self.expire)
        return True

    def expire(self):
        self.timer = None
        if self.fits(self.frame):
            self.timer = self.widget.after(50, self.expire)
        else:
            self.hide()

    def hide(self):
        if self.timer is not None:
            self.widget.after_cancel(self.timer)
            self.timer = None
        self.frame = None
        self.widget.withdraw()
        self.canvas.delete("badge")
