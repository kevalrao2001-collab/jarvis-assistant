"""Reminders & timers: a small persistent scheduler plus skills to manage it."""
from __future__ import annotations

import datetime as dt
import json
import re
import threading
import time
import uuid
from pathlib import Path

from jarvis.skills.base import tool
from jarvis.skills.registry import Context

_DURATION = re.compile(r"(?i)(\d+)\s*(s|sec|secs|seconds?|m|min|mins|minutes?|h|hr|hrs|hours?|d|days?)")


def parse_delay(text: str) -> int | None:
    """'10m', '2 hours 30 min', 'in 45 seconds' -> seconds."""
    total = 0
    found = False
    for num, unit in _DURATION.findall(text or ""):
        found = True
        u = unit.lower()[0]
        mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}[u]
        total += int(num) * mult
    return total if found else None


def parse_clock(text: str) -> dt.datetime | None:
    """Parse 'HH:MM', '7:30 pm', '7pm' into today's datetime (or tomorrow if past)."""
    text = (text or "").strip().lower()
    m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", text)
    if not m:
        return None
    hour = int(m.group(1))
    minute = int(m.group(2) or 0)
    ampm = m.group(3)
    if ampm == "pm" and hour < 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0
    now = dt.datetime.now()
    when = now.replace(hour=hour % 24, minute=minute, second=0, microsecond=0)
    if when <= now:
        when += dt.timedelta(days=1)
    return when


class RemindersManager:
    def __init__(self, config):
        self.config = config
        base = Path(config.resolve("memory.data_dir", "."))
        base.mkdir(parents=True, exist_ok=True)
        self.file = base / "reminders.json"
        self.items: list[dict] = []
        self.on_due = None
        self._load()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="reminders", daemon=True)

    # -- io -----------------------------------------------------------
    def _load(self):
        try:
            if self.file.exists():
                self.items = json.loads(self.file.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            self.items = []

    def _save(self):
        try:
            self.file.write_text(json.dumps(self.items, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass

    # -- api ----------------------------------------------------------
    def add(self, text: str, due_ts: float, kind: str = "reminder") -> dict:
        item = {"id": uuid.uuid4().hex[:8], "text": text, "due": due_ts,
                "kind": kind, "created": time.time(), "fired": False}
        self.items.append(item)
        self._save()
        return item

    def list_pending(self) -> list[dict]:
        now = time.time()
        return [i for i in self.items if not i["fired"] and i["due"] > now - 5]

    def cancel(self, query: str) -> dict | None:
        q = query.lower()
        for i in self.items:
            if i["fired"]:
                continue
            if q in i["text"].lower() or q == i["id"]:
                self.items.remove(i)
                self._save()
                return i
        return None

    def start(self):
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self):
        self._stop.set()

    def _loop(self):
        while not self._stop.is_set():
            now = time.time()
            fired_any = False
            for item in list(self.items):
                if not item["fired"] and item["due"] <= now:
                    item["fired"] = True
                    fired_any = True
                    if self.on_due:
                        try:
                            self.on_due(item)
                        except Exception:
                            pass
            if fired_any:
                self.items = [i for i in self.items if not i["fired"]]
                self._save()
            time.sleep(1.0)


def register(ctx: Context, reg) -> None:
    def mgr() -> RemindersManager:
        m = ctx.reminders
        if m is None:
            raise RuntimeError("reminder system not initialised")
        return m

    @tool("set_reminder", "Set a reminder or timer. Give either a delay like '10 minutes' or a clock time like '3:30 pm'. "
                          "Use delay for 'in X minutes', at_time for 'at 5pm'.")
    async def set_reminder(text: str, delay: str = "", at_time: str = ""):
        if delay:
            secs = parse_delay(delay)
            if not secs:
                return f"I couldn't understand the delay '{delay}'. Try '10 minutes'."
            due = time.time() + secs
            mgr().add(text, due, kind="timer")
            return {"speech": f"Setting a reminder in {_human(secs)}: {text}."}
        if at_time:
            when = parse_clock(at_time)
            if not when:
                return f"I couldn't understand the time '{at_time}'."
            mgr().add(text, when.timestamp(), kind="reminder")
            return {"speech": f"Reminder set for {when.strftime('%I:%M %p')}: {text}."}
        return "Tell me when — a delay like '20 minutes' or a time like '5pm'."

    @tool("list_reminders", "List all pending reminders and timers.")
    async def list_reminders():
        pending = sorted(mgr().list_pending(), key=lambda x: x["due"])
        if not pending:
            return {"speech": "You have no reminders."}
        out = []
        for i in pending:
            mins = int((i["due"] - time.time()) / 60)
            out.append(f"{i['text']} in {mins} min")
        return {"speech": "You have: " + "; ".join(out) + "."}

    @tool("cancel_reminder", "Cancel a reminder by a keyword from its text.")
    async def cancel_reminder(keyword: str):
        hit = mgr().cancel(keyword)
        if hit:
            return {"speech": f"Cancelled reminder: {hit['text']}."}
        return f"No pending reminder matching '{keyword}'."

    reg.add(set_reminder); reg.add(list_reminders); reg.add(cancel_reminder)


def _human(secs: int) -> str:
    if secs < 60:
        return f"{secs} seconds"
    if secs < 3600:
        return f"{secs // 60} minutes"
    if secs < 86400:
        h = secs // 3600
        m = (secs % 3600) // 60
        return f"{h} hours" + (f" {m} minutes" if m else "")
    return f"{secs // 86400} days"