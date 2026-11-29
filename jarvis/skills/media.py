"""Media control skills: playback transport, open media, clipboard."""
from __future__ import annotations

import os
from pathlib import Path

import keyboard

from jarvis.skills import util
from jarvis.skills.base import tool
from jarvis.skills.registry import Context

_TRANSPORT = {
    "play": "play/pause media",
    "pause": "play/pause media",
    "resume": "play/pause media",
    "toggle": "play/pause media",
    "next": "next track",
    "skip": "next track",
    "previous": "previous track",
    "prev": "previous track",
    "back": "previous track",
    "stop": "stop media",
}


def register(ctx: Context, reg) -> None:
    @tool("media_control", "Control whatever media is playing: play, pause, next, previous, stop.")
    async def media_control(action: str = "play"):
        key = _TRANSPORT.get(action.lower())
        if not key:
            return f"Unknown media action {action}. Use play, pause, next, previous or stop."
        keyboard.press_and_release(key)
        return {"speech": f"Media {action}."}

    @tool("play_media_file", "Open and play a local audio or video file with the default player.")
    async def play_media_file(path: str):
        p = Path(os.path.expanduser(path.strip().strip('"')))
        if not p.exists():
            return f"No media at {p}"
        util.open_with_default(p)
        return {"speech": f"Playing {p.name}."}

    @tool("copy_to_clipboard", "Copy text to the clipboard.")
    async def copy_to_clipboard(text: str):
        import pyperclip
        pyperclip.copy(text)
        return {"speech": "Copied to clipboard."}

    @tool("read_clipboard", "Read the current clipboard contents.")
    async def read_clipboard():
        import pyperclip
        try:
            return {"clipboard": pyperclip.paste()}
        except Exception as exc:
            return f"Clipboard unreadable: {exc}"

    @tool("set_media_volume", "Increase or decrease media volume by media keys.")
    async def set_media_volume(direction: str = "up"):
        keyboard.press_and_release("volume up" if direction != "down" else "volume down")
        return {"speech": "Done."}

    reg.add(media_control); reg.add(play_media_file)
    reg.add(copy_to_clipboard); reg.add(read_clipboard); reg.add(set_media_volume)