"""Always-on-top HUD overlay — a small glowing orb + live captions.

Runs tkinter in its own thread with its own mainloop so it never blocks the
assistant.  Bus events are marshalled through a thread-safe queue.
"""
from __future__ import annotations

import queue
import threading
import time
import tkinter as tk

from jarvis.logging_setup import get_logger

log = get_logger("ui.hud")

STATE_COLORS = {
    "idle": "#2b3a55",
    "listening": "#1fbf75",
    "thinking": "#e0a72a",
    "speaking": "#3aa0ff",
    "muted": "#6b6b6b",
}


class HUD:
    def __init__(self, config, bus, state):
        self.config = config
        self.bus = bus
        self.state = state
        self._q: "queue.Queue[tuple[str, dict]]" = queue.Queue()
        self._root = None
        self._canvas = None
        self._thread = None
        self._running = False
        self._wire()

    def _wire(self):
        for ev in ("wake:detected", "listener:capture", "user:said", "assistant:said",
                   "assistant:thinking", "tool:call", "proactive:speak", "tts:start"):
            self.bus.subscribe(ev, self._enqueue(ev))

    def _enqueue(self, ev):
        def handler(**payload):
            try:
                self._q.put_nowait((ev, payload))
            except queue.Full:
                pass
        return handler

    # ------------------------------------------------------------------
    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, name="hud", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._root:
            try:
                self._root.after(0, self._root.destroy)
            except Exception:
                pass

    # ------------------------------------------------------------------
    def _run(self) -> None:
        try:
            root = tk.Tk()
        except Exception as exc:
            log.warning("HUD unavailable: %s", exc)
            return
        self._root = root
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        try:
            root.attributes("-alpha", 0.92)
        except tk.TclError:
            pass
        root.configure(bg="#12141c")

        w, h = 340, 150
        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        x = sw - w - 28
        y = sh - h - 70
        root.geometry(f"{w}x{h}+{x}+{y}")

        canvas = tk.Canvas(root, width=70, height=h, bg="#12141c", highlightthickness=0)
        canvas.pack(side="left", fill="y")
        self._canvas = canvas
        self._orb = canvas.create_oval(12, 55, 58, 101, fill=STATE_COLORS["idle"], outline="")
        self._glow = canvas.create_oval(6, 49, 64, 107, fill="", outline="#2b3a55", width=2)

        right = tk.Frame(root, bg="#12141c")
        right.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=8)
        self._title = tk.Label(right, text=self.config.assistant.name.upper(), fg="#7fd4ff",
                               bg="#12141c", font=("Segoe UI Semibold", 11), anchor="w")
        self._title.pack(fill="x")
        self._status = tk.Label(right, text="idle", fg="#8aa0b8", bg="#12141c",
                                font=("Segoe UI", 9), anchor="w")
        self._status.pack(fill="x")
        self._caption = tk.Label(right, text="", fg="#e8eef5", bg="#12141c",
                                 font=("Segoe UI", 9), wraplength=250, justify="left", anchor="nw")
        self._caption.pack(fill="both", expand=True, pady=(6, 0))

        self._caption_text = ""
        self._status_text = "idle"
        root.after(120, self._poll)
        root.protocol("WM_DELETE_WINDOW", lambda: None)
        _enable_drag(root)
        try:
            root.mainloop()
        except Exception:
            pass

    def _poll(self) -> None:
        try:
            while True:
                ev, payload = self._q.get_nowait()
                self._handle(ev, payload)
        except queue.Empty:
            pass
        self._apply()
        if self._running and self._root:
            self._root.after(120, self._poll)

    def _handle(self, ev: str, p: dict) -> None:
        if ev == "user:said":
            self._caption_text = "You: " + p.get("text", "")
        elif ev == "assistant:said":
            self._caption_text = self.config.assistant.name + ": " + p.get("text", "")
        elif ev == "assistant:thinking":
            self._caption_text = "… " + p.get("preview", "thinking")
        elif ev == "tool:call":
            self._caption_text = f"⚙ {p.get('name','')}"
        elif ev == "proactive:speak":
            self._caption_text = "◈ " + p.get("text", "")
        elif ev == "wake:detected":
            self._caption_text = "✦ woken"

    def _apply(self) -> None:
        s = self.state.snapshot()
        if s.get("speaking"):
            status = "speaking"
        elif s.get("processing"):
            status = "thinking"
        elif s.get("listening"):
            status = "listening"
        elif s.get("muted"):
            status = "muted"
        else:
            status = "idle"
        if self._root is None:
            return
        self._orb_set(STATE_COLORS.get(status, "#2b3a55"))
        if status != self._status_text:
            self._status_text = status
            self._status.config(text=status)
        if self._caption_text != self._caption.cget("text"):
            self._caption.config(text=self._caption_text[:180])

    def _orb_set(self, color: str) -> None:
        try:
            self._canvas.itemconfig(self._orb, fill=color)
            self._canvas.itemconfig(self._glow, outline=color)
        except Exception:
            pass


def _enable_drag(root) -> None:
    def start(e):
        root._dx, root._dy = e.x, e.y

    def drag(e):
        root.geometry(f"+{root.winfo_x() + e.x - root._dx}+{root.winfo_y() + e.y - root._dy}")

    for widget in (root,):
        widget.bind("<Button-1>", start)
        widget.bind("<B1-Motion>", drag)