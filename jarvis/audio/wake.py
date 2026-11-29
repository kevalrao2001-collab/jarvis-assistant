"""Wake-word detection using openwakeword (offline models bundled by pip)."""
from __future__ import annotations

import threading

import numpy as np

from jarvis.logging_setup import get_logger

log = get_logger("audio.wake")


class WakeWord:
    """Wrap an openwakeword Model with a threshold and cooldown.

    Slightly unusual usage: openwakeword wants ~1s rolling context. The
    listener feeds it every ~30-50ms chunk; it returns confidences per label.
    """

    def __init__(self, word: str = "hey jarvis", sensitivity: float = 0.5,
                 cooldown_seconds: float = 3.0):
        self.word = word
        self._score_key = self._normalize(word)
        self.sensitivity = sensitivity
        self.cooldown = cooldown_seconds
        self._model = None
        self._lock = threading.Lock()
        self._last_trigger = 0.0
        self._rolling = np.zeros(1280, dtype=np.int16)  # 80ms * 16000 = 1280

    def _load(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from openwakeword import Model
            self._model = Model(inference_framework="onnx")
        return self._model

    def feed(self, chunk: np.ndarray) -> bool:
        """Feed a mono 16k chunk (~1280 samples). Returns True if phrase heard.

        The listener provides normalized float32 audio, but openWakeWord's
        feature extractor requires 16-bit PCM.  Convert here so the model
        receives real samples instead of truncating floats to zero.
        """
        model = self._load()
        if chunk.dtype != np.int16:
            chunk = np.clip(chunk, -1.0, 1.0)
            chunk = (chunk * 32767).astype(np.int16)
        self._rolling = np.concatenate([self._rolling, chunk])[-1280:]
        if len(self._rolling) < 800:
            return False
        scores = model.predict(self._rolling)
        # openWakeWord labels use underscores ("hey_jarvis"), while config
        # values are human phrases ("hey jarvis").  Try the normalized key
        # first and the raw key second for custom models.
        conf = max(float(scores.get(self._score_key, 0.0)),
                   float(scores.get(self.word, 0.0)))
        if conf >= 0.1:
            log.debug("wake %r score %.3f", self._score_key, conf)
        triggered = conf >= self.sensitivity
        if triggered:
            self._last_trigger = _now()
            return True
        return False

    @property
    def phrase(self) -> str:
        return self.word

    @staticmethod
    def _normalize(word: str) -> str:
        """Match openWakeWord's underscore labels: 'hey jarvis' -> 'hey_jarvis'."""
        return "_".join(word.strip().lower().replace("-", "_").split())

    def in_cooldown(self) -> bool:
        return _now() - self._last_trigger < self.cooldown

    def reset(self):
        self._rolling = np.zeros(1280, dtype=np.float32)


def _now() -> float:
    import time
    return time.time()