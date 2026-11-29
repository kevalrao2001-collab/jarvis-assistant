"""Named proactive behaviours (conditions that can trigger Jarvis to speak)."""
from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass, field

import psutil


@dataclass
class Condition:
    name: str
    cooldown: float = 1800.0     # seconds between repeats
    level: int = 1               # 0 critical .. 2 chatty
    once_per_day: bool = False
    last_fired: float = 0.0
    _day: str = ""

    def ready(self) -> bool:
        if self.once_per_day:
            today = dt.date.today().isoformat()
            if self._day == today:
                return False
        return (time.time() - self.last_fired) >= self.cooldown

    def fire(self) -> None:
        self.last_fired = time.time()
        if self.once_per_day:
            self._day = dt.date.today().isoformat()

    def check(self, ctx) -> str | None:
        raise NotImplementedError


class MorningBriefing(Condition):
    def __init__(self, at: str):
        super().__init__("morning_briefing", cooldown=6 * 3600, level=1, once_per_day=True)
        self.at = at

    def check(self, ctx):
        now = dt.datetime.now()
        target = _parse_hhmm(self.at)
        if target is None or now.hour != target[0] or now.minute < target[1]:
            return None
        # only in a 15-minute window after target
        if (now.hour * 60 + now.minute) - (target[0] * 60 + target[1]) > 15:
            return None
        facts = ctx.memory.recent_facts(3)
        try:
            bat = psutil.sensors_battery()
            bat_txt = f"Battery at {int(bat.percent)} percent." if bat else ""
        except Exception:
            bat_txt = ""
        pending = ctx.reminders.list_pending() if ctx.reminders else []
        rem_txt = f"You have {len(pending)} reminders." if pending else ""
        prompt = (
            f"Write a short, warm, 2-sentence good-morning briefing for the user. "
            f"Today is {now.strftime('%A %B %d')}. It is {now.strftime('%I:%M %p')}. "
            f"{bat_txt} {rem_txt} Things you remember about them: {'; '.join(facts)}. "
            "Be natural, no markdown, no lists."
        )
        text = ctx.brain.generate(prompt, max_tokens=120) or \
            f"Good morning! It's {now.strftime('%A %B %d')}, {now.strftime('%I:%M %p')}."
        return text


class EveningRecap(Condition):
    def __init__(self, at: str):
        super().__init__("evening_recap", cooldown=6 * 3600, level=2, once_per_day=True)
        self.at = at

    def check(self, ctx):
        now = dt.datetime.now()
        target = _parse_hhmm(self.at)
        if target is None:
            return None
        if (now.hour * 60 + now.minute) - (target[0] * 60 + target[1]) > 15 or \
                (now.hour * 60 + now.minute) < target[0] * 60 + target[1]:
            return None
        pending = ctx.reminders.list_pending() if ctx.reminders else []
        rem = f"You still have {len(pending)} reminders for later." if pending else "You're all caught up on reminders."
        return f"Winding down — it's {now.strftime('%I:%M %p')}. {rem} Want me to do anything before you stop?"


class IdleNudge(Condition):
    def __init__(self, after_minutes: int):
        super().__init__("idle_nudge", cooldown=45 * 60, level=2)
        self.after = after_minutes * 60

    def check(self, ctx):
        idle = ctx.state.idle_seconds
        if idle < self.after:
            return None
        if ctx.state.get("speaking") or ctx.state.get("processing"):
            return None
        minutes = int(idle // 60)
        active = _foreground()
        if active:
            return f"You've been quiet for {minutes} minutes on {active}. Need anything?"
        return f"Heads up — it's been {minutes} minutes. Want a quick status update?"


class LowBattery(Condition):
    def __init__(self, threshold: int):
        super().__init__("low_battery", cooldown=10 * 60, level=0)
        self.threshold = threshold

    def check(self, ctx):
        try:
            bat = psutil.sensors_battery()
        except Exception:
            return None
        if not bat or bat.power_plugged:
            return None
        if int(bat.percent) <= self.threshold:
            return f"Heads up — battery is down to {int(bat.percent)} percent. You may want to plug in."
        return None


class LowDisk(Condition):
    def __init__(self, min_gb: float):
        super().__init__("low_disk", cooldown=6 * 3600, level=1)
        self.min_gb = min_gb

    def check(self, ctx):
        for part in psutil.disk_partitions():
            try:
                if "fixed" not in part.opts and part.fstype == "":
                    continue
                u = psutil.disk_usage(part.mountpoint)
            except (PermissionError, OSError):
                continue
            if u.free / 1e9 < self.min_gb:
                return (f"Your {part.device} drive only has {u.free / 1e9:.1f} GB free. "
                        "Want me to find big files or clear the recycle bin?")
        return None


class HighCPU(Condition):
    def __init__(self, threshold: int, minutes: int):
        super().__init__("high_cpu", cooldown=20 * 60, level=2)
        self.threshold = threshold
        self.minutes = minutes
        self._hot_since = 0.0

    def check(self, ctx):
        cpu = psutil.cpu_percent(interval=0.5)
        if cpu >= self.threshold:
            if self._hot_since == 0:
                self._hot_since = time.time()
            elif time.time() - self._hot_since > self.minutes * 60:
                from jarvis.skills.util import process_list
                top = max(process_list(), key=lambda p: p["cpu"], default=None)
                name = f" — {top['name']} is the heaviest at {top['cpu']}%" if top else ""
                self._hot_since = time.time()
                return f"CPU has been pegged above {self.threshold}% for a while{name}."
        else:
            self._hot_since = 0.0
        return None


def _parse_hhmm(text: str):
    try:
        h, m = text.split(":")
        return int(h), int(m)
    except (ValueError, AttributeError):
        return None


def _foreground():
    try:
        from jarvis.skills.util import foreground_window
        return foreground_window()
    except Exception:
        return ""