"""Phase 1 regression test: interrupting speech must not kill the TTS worker."""
from __future__ import annotations

import threading
import unittest
from unittest import mock

from jarvis.audio.tts import TTS
from jarvis.config import Config
from jarvis.core.bus import EventBus
from jarvis.core.state import State


class TTSFallbackTest(unittest.TestCase):
    def _tts(self):
        return TTS(Config({"tts": {"engines": ["edge", "sapi"]}}), EventBus(), State())

    def test_empty_edge_falls_back_to_sapi(self):
        tts = self._tts()
        calls = []
        tts._test_net = lambda: True
        tts._play_edge = lambda text: calls.append("edge") or False
        tts._play_sapi = lambda text: calls.append("sapi") or True

        tts._speak_blocking("hello")

        self.assertEqual(calls, ["edge", "sapi"])
        self.assertEqual(tts._backend, "sapi")

    def test_edge_error_falls_back_to_sapi(self):
        tts = self._tts()
        calls = []
        tts._test_net = lambda: True

        def failing_edge(_text):
            calls.append("edge")
            raise RuntimeError("403")

        tts._play_edge = failing_edge
        tts._play_sapi = lambda text: calls.append("sapi") or True

        tts._speak_blocking("hello")

        self.assertEqual(calls, ["edge", "sapi"])
        self.assertEqual(tts._backend, "sapi")


    def test_failed_engine_is_bypassed_for_rest_of_session(self):
        tts = self._tts()
        calls = []
        tts._test_net = lambda: True
        tts._play_edge = lambda text: calls.append("edge") or False
        tts._play_sapi = lambda text: calls.append("sapi") or True

        tts._speak_blocking("one")
        tts._speak_blocking("two")

        self.assertEqual(calls, ["edge", "sapi", "sapi"])
        self.assertIn("edge", tts._dead_engines)

    def test_disabled_tts_does_not_start_or_queue(self):
        tts = TTS(Config({}), EventBus(), State(), enabled=False)
        tts.start()
        tts.speak("hello")
        self.assertIsNone(tts._thread)
        self.assertTrue(tts.queue.empty())


class TTSInterruptTest(unittest.TestCase):
    def test_stop_interrupts_current_utterance_but_worker_survives(self):
        tts = TTS(Config({}), EventBus(), State())
        first_started = threading.Event()
        release_first = threading.Event()
        second_seen = threading.Event()

        def fake_speak(text):
            if text == "first":
                first_started.set()
                release_first.wait(2)
            elif text == "second":
                second_seen.set()

        tts._speak_blocking = fake_speak

        try:
            with mock.patch("jarvis.audio.tts.player.stop"):
                tts.start()
                tts.speak("first")
                self.assertTrue(first_started.wait(2), "first utterance never started")

                tts.stop()
                self.assertFalse(tts._stop_requested.is_set())
                release_first.set()

                tts.speak("second")
                self.assertTrue(second_seen.wait(2), "worker did not speak after stop")
                self.assertTrue(tts._thread.is_alive(), "TTS worker died after stop")
        finally:
            with mock.patch("jarvis.audio.tts.player.stop"):
                tts.shutdown()
            if tts._thread:
                tts._thread.join(2)


if __name__ == "__main__":
    unittest.main()
