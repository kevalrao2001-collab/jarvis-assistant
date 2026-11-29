"""Input-automation skills: typing, hotkeys, mouse, window focus."""
from __future__ import annotations

import ctypes
import time

import keyboard

from jarvis.skills.base import tool
from jarvis.skills.registry import Context


def register(ctx: Context, reg) -> None:
    @tool("type_text", "Type text into the currently focused application (as if on the keyboard).")
    async def type_text(text: str):
        keyboard.write(text, delay=0.02)
        return {"speech": "Typed it."}

    @tool("press_hotkey", "Press a keyboard shortcut, e.g. 'ctrl+c', 'alt+tab', 'win+d', 'ctrl+shift+t'.")
    async def press_hotkey(keys: str):
        combo = "+".join(k.strip() for k in keys.replace(" ", "").split("+"))
        keyboard.press_and_release(combo)
        return {"speech": f"Pressed {keys}."}

    @tool("show_desktop", "Minimize everything and show the desktop (Win+D).")
    async def show_desktop():
        keyboard.press_and_release("win+d")
        return {"speech": "Showing desktop."}

    @tool("task_view", "Open Task View / window switcher (Win+Tab).")
    async def task_view():
        keyboard.press_and_release("win+tab")
        return {"speech": "Opening task view."}

    @tool("focus_window", "Bring a window to the front by matching part of its title.")
    async def focus_window(title: str):
        found = _focus_window(title)
        return {"speech": f"Focused '{title}'." if found else f"No open window matching '{title}'."}

    @tool("list_windows", "List the titles of all visible windows currently open.")
    async def list_windows():
        return {"windows": _list_windows()}

    @tool("mouse_click", "Click the mouse at coordinates or at the current position. button: left/right.")
    async def mouse_click(button: str = "left", x: int = -1, y: int = -1):
        if x >= 0 and y >= 0:
            ctypes.windll.user32.SetCursorPos(int(x), int(y))
        flag = 0x0002 if button == "left" else 0x0008
        ctypes.windll.user32.mouse_event(flag, 0, 0, 0, 0)
        ctypes.windll.user32.mouse_event(flag << 1, 0, 0, 0, 0)
        return {"speech": "Clicked."}

    @tool("scroll", "Scroll up or down by an amount.")
    async def scroll(direction: str = "down", amount: int = 3):
        delta = 120 * max(1, int(amount))
        ctypes.windll.user32.mouse_event(0x0800, 0, 0, delta if direction == "up" else -delta, 0)
        return {"speech": f"Scrolled {direction}."}

    reg.add(type_text); reg.add(press_hotkey); reg.add(show_desktop)
    reg.add(task_view); reg.add(focus_window); reg.add(list_windows)
    reg.add(mouse_click); reg.add(scroll)


# ---- window enumeration helpers -------------------------------------------------
def _list_windows() -> list[str]:
    user32 = ctypes.windll.user32
    titles = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def cb(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            if length:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                t = buf.value.strip()
                if t:
                    titles.append(t)
        return True

    user32.EnumWindows(cb, 0)
    return titles


def _focus_window(title: str) -> bool:
    user32 = ctypes.windll.user32
    target = [None]

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def cb(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            if length:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                if title.lower() in buf.value.lower():
                    target[0] = hwnd
                    return False
        return True

    user32.EnumWindows(cb, 0)
    if target[0]:
        user32.ShowWindow(target[0], 9)      # SW_RESTORE
        user32.SetForegroundWindow(target[0])
        return True
    return False