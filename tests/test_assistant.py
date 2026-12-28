"""Phase 3 regression test: --no-voice skips listener, TTS and hotkeys."""
from __future__ import annotations

import io
import tempfile
import threading
import time
import unittest
from unittest.mock import AsyncMock, patch

from rich.console import Console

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


class CapabilityShortcutTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = load_config()
        cfg.raw()["memory"]["data_dir"] = tmp.name
        self.assistant = Assistant(cfg, voice=False)
        self.spoken = []
        self.assistant.tts.speak = lambda text, **kw: self.spoken.append(text)

    def test_capability_question_uses_tool_without_llm(self):
        with patch.object(self.assistant.brain, "chat",
                          side_effect=AssertionError("LLM should not be called")):
            self.assistant.handle_utterance("What can you do?")
        self.assertEqual(len(self.spoken), 1)
        self.assertIn("reminders", self.spoken[0].lower())
        self.assertIn("web", self.spoken[0].lower())


class _FakeTextInput:
    instances: list = []

    def __init__(self, console=None):
        self.console = console
        self.on_text = None
        self.stop = None
        _FakeTextInput.instances.append(self)

    def start(self, on_text, stop_event=None):
        self.on_text = on_text
        self.stop = stop_event or threading.Event()
        # Deliberately not started: the test drives the callback directly.
        return threading.Thread(target=lambda: None)


class HybridTextInputTest(unittest.TestCase):
    def _assistant(self) -> Assistant:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = load_config()
        cfg.raw()["memory"]["data_dir"] = tmp.name
        return Assistant(cfg, voice=False)

    def test_rich_prompt_routes_nonempty_lines(self):
        from jarvis.ui.console import TextInput

        prompts = []
        answers = iter(["", "  open YouTube  ", "ignored"])
        received = []
        stop = threading.Event()

        def on_text(text):
            received.append(text)
            stop.set()

        with patch("jarvis.ui.console.Prompt.ask",
                   side_effect=lambda prompt, console=None: (
                       prompts.append(prompt) or next(answers))):
            TextInput(Console(file=io.StringIO())).run(on_text, stop)

        self.assertEqual(received, ["open YouTube"])
        self.assertTrue(any("You" in p and "›" in p for p in prompts))

    def test_ctrl_c_on_prompt_sets_stop_without_raising(self):
        from jarvis.ui.console import TextInput

        stop = threading.Event()
        with patch("jarvis.ui.console.Prompt.ask",
                   side_effect=KeyboardInterrupt):
            TextInput(Console(file=io.StringIO())).run(lambda text: None, stop)
        self.assertTrue(stop.is_set())

    def test_run_forever_routes_typed_text_to_assistant(self):
        _FakeTextInput.instances.clear()
        assistant = self._assistant()
        with patch("jarvis.ui.console.TextInput", _FakeTextInput), \
                patch.object(assistant, "handle_utterance") as handle:
            thread = threading.Thread(target=assistant.run_forever, daemon=True)
            thread.start()
            deadline = time.time() + 2
            while not _FakeTextInput.instances and time.time() < deadline:
                time.sleep(0.01)
            self.assertTrue(_FakeTextInput.instances)
            instance = _FakeTextInput.instances[0]
            instance.on_text("open YouTube")
            handle.assert_called_once_with("open YouTube", source="text")
            instance.stop.set()
            thread.join(2)
        self.assertFalse(thread.is_alive())

    def test_run_forever_swallows_main_thread_keyboard_interrupt(self):
        assistant = self._assistant()

        class _Stop:
            def __init__(self):
                self.set_calls = 0

            def clear(self):
                pass

            def wait(self, timeout):
                raise KeyboardInterrupt

            def set(self):
                self.set_calls += 1

        stop = _Stop()
        assistant._text_stop = stop
        with patch("jarvis.ui.console.TextInput", _FakeTextInput):
            assistant.run_forever()
        self.assertEqual(stop.set_calls, 1)

    def test_shutdown_signals_text_input_stop(self):
        assistant = self._assistant()
        assistant.shutdown()
        self.assertTrue(assistant._text_stop.is_set())


class QuickCommandTest(unittest.TestCase):
    def _assistant(self) -> Assistant:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = load_config()
        cfg.raw()["memory"]["data_dir"] = tmp.name
        assistant = Assistant(cfg, voice=False)
        assistant.tts.speak = lambda text, **kw: None
        return assistant

    def test_exit_commands_shut_down_without_llm(self):
        for word in ("exit", "quit", "shutdown"):
            with self.subTest(word=word):
                assistant = self._assistant()
                with patch.object(assistant, "shutdown") as shutdown, \
                        patch.object(assistant.brain, "chat",
                                     side_effect=AssertionError("LLM called")):
                    assistant.handle_utterance(f"  {word}.  ")
                shutdown.assert_called_once_with()

    def test_open_youtube_uses_open_website_without_llm(self):
        assistant = self._assistant()
        with patch.object(assistant, "_exec_tool", new_callable=AsyncMock) as execute, \
                patch.object(assistant.brain, "chat",
                             side_effect=AssertionError("LLM called")):
            execute.return_value = ("Opening https://www.youtube.com.", None, {})
            assistant.handle_utterance("open YouTube")
        execute.assert_awaited_once_with(
            "open_website", {"url": "https://www.youtube.com"})

    def test_open_url_uses_open_website(self):
        assistant = self._assistant()
        with patch.object(assistant, "_exec_tool", new_callable=AsyncMock) as execute:
            execute.return_value = ("Opening https://example.com/path.", None, {})
            assistant.handle_utterance("go to example.com/path")
        execute.assert_awaited_once_with(
            "open_website", {"url": "https://example.com/path"})

    def test_open_app_uses_launch_app(self):
        assistant = self._assistant()
        with patch.object(assistant, "_exec_tool", new_callable=AsyncMock) as execute:
            execute.return_value = ("Opening notepad.", None, {})
            assistant.handle_utterance("open notepad")
        execute.assert_awaited_once_with("launch_app", {"app": "notepad"})


if __name__ == "__main__":
    unittest.main()
