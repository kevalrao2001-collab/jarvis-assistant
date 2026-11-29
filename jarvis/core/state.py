"""Thread-safe shared state for the whole application."""
from __future__ import annotations

import threading
import time
from typing import Any


class State:
    def __init__(self):
        self._lock = threading.Lock()
        self._values: dict[str, Any] = {
            "listening": False,
            "speaking": False,
            "muted": False,
            "processing": False,
            "last_user_text": "",
            "last_assistant_text": "",
            "last_speech_at": time.time(),
            "started_at": time.time(),
        }

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._values[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._values.get(key, default)

    def update(self, **kwargs) -> None:
        with self._lock:
            self._values.update(kwargs)

    def mark_speech(self) -> None:
        with self._lock:
            self._values["last_speech_at"] = time.time()

    @property
    def idle_seconds(self) -> float:
        return time.time() - self.get("last_speech_at", time.time())

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._values)