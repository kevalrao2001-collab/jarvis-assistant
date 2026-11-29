"""The proactive engine: periodically evaluates conditions and speaks up unprompted."""
from __future__ import annotations

import threading
import time

from jarvis.proactive.conditions import (
    Condition, EveningRecap, HighCPU, IdleNudge, LowBattery, LowDisk, MorningBriefing,
)

LEVEL_GATE = {0: 0.0, 1: 0.25, 2: 0.60}   # required proactivity to allow this level
# Level 2 must stay <= assistant.proactivity in config.yaml (0.6) so evening
# recaps and idle nudges actually fire.


class ProactiveEngine:
    def __init__(self, ctx):
        self.ctx = ctx
        self.config = ctx.config
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="proactive", daemon=True)
        self.proactivity = ctx.config.get_typed("assistant.proactivity", 0.5)
        self.min_quiet = ctx.config.get_typed("proactive.min_quiet_seconds", 90)
        self.conditions: list[Condition] = []
        self._build()

    def _build(self) -> None:
        p = self.config.proactive
        if self.config.get("proactive.morning_briefing"):
            self.conditions.append(MorningBriefing(p.morning_briefing))
        if self.config.get("proactive.evening_recap"):
            self.conditions.append(EveningRecap(p.evening_recap))
        if self.config.get_typed("proactive.remind_idle", True):
            self.conditions.append(IdleNudge(self.config.get_typed("proactive.idle_check_after_min", 45)))
        if self.config.get_typed("proactive.watch_battery", True):
            self.conditions.append(LowBattery(self.config.get_typed("proactive.low_battery_min", 25)))
        if self.config.get_typed("proactive.watch_disk", True):
            self.conditions.append(LowDisk(self.config.get_typed("proactive.low_disk_gb", 10)))
        if self.config.get_typed("proactive.watch_cpu", False):
            self.conditions.append(HighCPU(
                self.config.get_typed("proactive.high_cpu_threshold", 85),
                self.config.get_typed("proactive.high_cpu_minutes", 5)))

    # ------------------------------------------------------------------
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def register(self, condition: Condition) -> None:
        self.conditions.append(condition)

    def _loop(self) -> None:
        poll = self.config.get_typed("proactive.poll_seconds", 20)
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception:
                pass
            self._stop.wait(poll)

    def _tick(self) -> None:
        # never interrupt an active exchange
        if self.ctx.state.get("processing") or self.ctx.state.get("speaking") \
                or self.ctx.state.get("listening") or self.ctx.state.get("muted"):
            return
        if self.ctx.state.idle_seconds < self.min_quiet:
            return
        for cond in self.conditions:
            if not cond.ready():
                continue
            gate = LEVEL_GATE.get(cond.level, 1.0)
            if self.proactivity < gate:
                continue
            try:
                message = cond.check(self.ctx)
            except Exception:
                continue
            if message:
                cond.fire()
                self.speak_proactively(message, cond.name)
                break   # one proactive utterance per tick

    def speak_proactively(self, message: str, source: str) -> None:
        self.ctx.bus.emit("proactive:speak", text=message, source=source)
        self.ctx.memory.remember(f"[proactive/{source}] {message}", category="event")
        if self.ctx.tts:
            self.ctx.tts.speak(message, interrupt=False)

    def suggest(self, text: str) -> None:
        """Called by the orchestrator to offer a follow-up suggestion."""
        if not self.config.get_typed("proactive.auto_suggestions", True):
            return
        if self.proactivity < LEVEL_GATE[2]:
            return
        self.speak_proactively(text, "suggestion")