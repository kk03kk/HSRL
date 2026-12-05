"""Register F7 on its own Win32 message queue so it also works over Hearthstone."""
import ctypes
from ctypes import wintypes


def open_console():
    """Keep one desktop console and bring it forward on repeated launches."""
    import os
    import time
    if os.name != "nt":
        return True
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    mutex = kernel.CreateMutexW(None, False, r"Local\HSRL.Desktop.37_2")
    if not mutex:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() != 183:
        # Windows releases the handle when this GUI process exits.
        return True
    kernel.CloseHandle(mutex)
    user = ctypes.WinDLL("user32")
    user.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user.FindWindowW.restype = wintypes.HWND
    user.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user.SetForegroundWindow.argtypes = [wintypes.HWND]
    for _ in range(25):
        existing = user.FindWindowW("TkTopLevel","HSRL Desktop")
        if existing:
            user.ShowWindow(existing,9)
            user.SetForegroundWindow(existing)
            break
        time.sleep(.1)
    return False


def listen(messages, stopped):
    user = ctypes.WinDLL("user32", use_last_error=True)
    if not user.RegisterHotKey(None, 1, 0x4000, 0x76):
        messages.put({"status": "F7 已被占用，可使用窗口内暂停按钮"})
        return
    msg = wintypes.MSG()
    try:
        while not stopped.wait(.025):
            while user.PeekMessageW(ctypes.byref(msg), None, 0x0312, 0x0312, 1):
                messages.put({"hotkey": True})
    finally:
        user.UnregisterHotKey(None, 1)
