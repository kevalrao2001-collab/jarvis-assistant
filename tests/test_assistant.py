"""Phase 3 regression test: --no-voice skips listener, TTS and hotkeys."""
from __future__ import annotations

import tempfile
import unittest

from jarvis.config import load_config
from jarvis.core.assistant import Assistant


class NoVoiceTest(unittest.TestCase):
    def _assistant(self) -> Assistant:
        cfg = load_config()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg.raw()["memory"]["data_dir"] = tmp.name
        return Assistant(cfg, voice=False)

    def test_no_voice_has_no_listener_and_disabled_tts(self):
        assistant = self._assistant()
        self.assertFalse(assistant.voice)
        self.assertIsNone(assistant.listener)
        self.assertFalse(assistant.tts.enabled)

    def test_start_skips_hotkeys_and_listener(self):
        assistant = self._assistant()
        hotkeys = []
        assistant.brain.ping = lambda: True
        assistant._init_ui = lambda: None
        assistant._init_hotkeys = lambda: hotkeys.append(True)
        assistant.reminders.start = lambda: None
        assistant.proactive.start = lambda: None
        assistant._warmup = lambda: None
        try:
            assistant.start()
            self.assertEqual(hotkeys, [])
            self.assertIsNone(assistant.listener)
        finally:
            assistant.shutdown()


if __name__ == "__main__":
    unittest.main()
