"""Lightweight energy-based voice activity detection."""
from __future__ import annotations

import numpy as np


class EnergyVAD:
    """Classifies a chunk as speech vs silence based on RMS gate with
    smoothing hysteresis so sounds don't clip in and out rapidly."""

    def __init__(self, threshold: float = 0.02, attack: float = 0.4, release: float = 0.9):
        self.threshold = threshold
        self.attack_smoothing = attack    # fast rise (speech appears quickly)
        self.release_smoothing = release  # slow fall (keep speaking = voiced)
        self._level = 0.0

    @staticmethod
    def rms(chunk: np.ndarray) -> float:
        if chunk.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))

    def is_speech(self, chunk: np.ndarray) -> bool:
        level = self.rms(chunk)
        if level > self._level:
            self._level = self.attack_smoothing * level + (1.0 - self.attack_smoothing) * self._level
        else:
            self._level = self.release_smoothing * level + (1.0 - self.release_smoothing) * self._level
        self._level = max(0.0, min(1.0, self._level))  # normalized 16k int16 => ~0..1
        return self._level >= self.threshold

    def reset(self):
        self._level = 0.0