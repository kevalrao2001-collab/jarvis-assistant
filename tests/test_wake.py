"""Phase 1 regression test: config phrases must map to openWakeWord labels."""
from __future__ import annotations

import unittest

import numpy as np

from jarvis.audio.wake import WakeWord


class _FakeModel:
    def __init__(self, scores: dict):
        self.scores = scores
        self.last_dtype = None
        self.last_max = 0

    def predict(self, chunk):
        self.last_dtype = chunk.dtype
        self.last_max = int(chunk.max())
        return self.scores


class WakeWordLabelTest(unittest.TestCase):
    def _word(self, phrase: str) -> WakeWord:
        wake = WakeWord(word=phrase, sensitivity=0.5, cooldown_seconds=3)
        wake._model = _FakeModel({"hey_jarvis": 0.87})
        return wake

    def test_space_phrase_matches_underscore_label(self):
        wake = self._word("hey jarvis")
        self.assertEqual(wake._score_key, "hey_jarvis")
        self.assertTrue(wake.feed(np.zeros(1280, dtype=np.float32)))

    def test_underscore_phrase_still_matches(self):
        wake = self._word("hey_jarvis")
        self.assertTrue(wake.feed(np.zeros(1280, dtype=np.float32)))

    def test_normalization_handles_case_and_hyphens(self):
        self.assertEqual(WakeWord._normalize("Hey-Jarvis"), "hey_jarvis")

    def test_float_audio_is_converted_to_pcm16(self):
        wake = WakeWord(word="hey jarvis", sensitivity=0.5)
        fake = _FakeModel({"hey_jarvis": 0.87})
        wake._model = fake
        wake.feed(np.full(1280, 0.5, dtype=np.float32))
        self.assertEqual(fake.last_dtype, np.int16)
        self.assertGreater(fake.last_max, 0)


if __name__ == "__main__":
    unittest.main()
