"""Minimal thread-safe pub/sub event bus used across JARVIS modules."""
from __future__ import annotations

import logging
import threading
from collections import defaultdict
from typing import Any, Callable

log = logging.getLogger("jarvis.bus")


class EventBus:
    def __init__(self):
        self._subs: dict[str, list[Callable]] = defaultdict(list)
        self._lock = threading.RLock()
        self._history: list[tuple[str, dict]] = []
        self.history_limit = 200

    def subscribe(self, event: str, handler: Callable) -> None:
        with self._lock:
            self._subs[event].append(handler)

    def unsubscribe(self, event: str, handler: Callable) -> None:
        with self._lock:
            try:
                self._subs[event].remove(handler)
            except ValueError:
                pass

    def emit(self, event: str, **payload: Any) -> None:
        with self._lock:
            handlers = list(self._subs.get(event, ()))
            self._history.append((event, payload))
            if len(self._history) > self.history_limit:
                self._history = self._history[-self.history_limit:]
        for handler in handlers:
            try:
                handler(**payload)
            except Exception:
                log.exception("handler for %r failed", event)

    def on(self, event: str):
        """Decorator form of subscribe."""
        def deco(fn):
            self.subscribe(event, fn)
            return fn
        return deco

    def poll(self, event: str, since: int = 0) -> list[dict]:
        """Return payloads for an event since history index `since`."""
        return [p for e, p in self._history[since:] if e == event]