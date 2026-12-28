"""Regression tests for live-test fixes: idle math, VAD, shutdown joins, LLM logs."""
from __future__ import annotations

import io
import json
import threading
import time
import unittest
from unittest import mock

from jarvis.config import Config, load_config
from jarvis.core.brain import Brain
from jarvis.core.state import State


class IdleMathTest(unittest.TestCase):
    def test_idle_seconds_starts_near_zero(self):
        s = State()
        self.assertLess(s.idle_seconds, 2.0,
                        "idle_seconds must measure from app start, not the Unix epoch")
        s.mark_speech()
        self.assertLess(s.idle_seconds, 1.0)


class VadConfigTest(unittest.TestCase):
    def test_config_vad_values(self):
        cfg = load_config()
        self.assertGreaterEqual(cfg.get_typed("audio.silence_seconds", 0), 1.0)
        self.assertLessEqual(cfg.get_typed("audio.silence_seconds", 0), 1.5)
        self.assertGreaterEqual(cfg.get_typed("audio.vad_threshold", 0.0), 0.05)
        self.assertLessEqual(cfg.get_typed("audio.max_utterance_seconds", 0), 10)


class BrainLogTest(unittest.TestCase):
    def test_chat_logs_prompt_size_and_first_token(self):
        cfg = Config({"llm": {"host": "http://localhost:11434",
                              "brain_model": "qwen2.5:3b", "temperature": 0.7,
                              "top_k": 40, "top_p": 0.9}})
        brain = Brain(cfg)
        lines = [
            json.dumps({"message": {"content": "Hello"}}),
            json.dumps({"message": {"content": " there"}, "done": True}),
        ]

        class FakeResponse:
            def raise_for_status(self):
                pass

            def iter_lines(self, decode_unicode=True):
                return iter(lines)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        with mock.patch("jarvis.core.brain.requests.post",
                        return_value=FakeResponse()) as post:
            with mock.patch("jarvis.core.brain.log") as log:
                reply = brain.chat([{"role": "user", "content": "hi"}])

        self.assertEqual(reply["content"], "Hello there")
        msgs = [c.args[0] for c in log.info.call_args_list]
        self.assertTrue(any("prompt_chars=" in m for m in msgs), msgs)
        self.assertTrue(any("first token" in m for m in msgs), msgs)
        self.assertTrue(any("ollama chat done" in m for m in msgs), msgs)
        import json as _json
        payload = _json.loads(post.call_args.kwargs["data"])
        self.assertEqual(payload["keep_alive"], -1)
        self.assertEqual(payload["options"]["num_ctx"], 4096)
        self.assertEqual(payload["options"]["num_thread"], 8)


class _FakeBrain:
    def embed_text(self, texts):
        return [[1.0, 0.0] for _ in texts]


class _FakeTool:
    def __init__(self, name):
        self.name = name
        self.description = name

    def to_openai(self):
        return {"type": "function", "function": {"name": self.name, "parameters": {}}}


class _FakeRegistry:
    def __init__(self, names):
        self._tools = [_FakeTool(name) for name in names]

    def all(self):
        return self._tools


class LatencyConfigTest(unittest.TestCase):
    def test_default_chat_model_is_lightweight(self):
        cfg = load_config()
        self.assertEqual(
            cfg.llm.brain_model,
            "huihui_ai/llama3.2-abliterate:3b-instruct-q4_K_M")
        self.assertEqual(cfg.llm.quick_model, "qwen2.5:1.5b")

    def test_tool_count_is_capped_at_fourteen(self):
        from jarvis.core.router import CORE_ORDER, MAX_TOOLS, SIM_K, ToolRouter

        self.assertEqual(len(CORE_ORDER), 8)
        self.assertEqual(SIM_K, 6)
        self.assertEqual(MAX_TOOLS, 14)

        names = [f"tool_{i:02d}" for i in range(40)] + list(CORE_ORDER)
        brain = _FakeBrain()
        router = ToolRouter(brain, _FakeRegistry(names))
        router.warm()
        schemas = router.schemas("hello", query_vector=[1.0, 0.0])
        self.assertLessEqual(len(schemas), 14)
        self.assertTrue(any(s["function"]["name"] in CORE_ORDER for s in schemas))

    def test_schema_description_is_minified(self):
        from jarvis.skills.base import Tool

        t = Tool(name="x", description="  do   a\n thing  ", parameters={}, function=lambda: None)
        schema = t.to_openai()["function"]
        self.assertEqual(schema["description"], "do a thing")
        self.assertNotIn("properties", schema["parameters"])
        self.assertNotIn("required", schema["parameters"])


class SilenceCutoffTest(unittest.TestCase):
    def test_background_hum_does_not_block_silence_cutoff(self):
        import numpy as np
        from jarvis.audio.listener import Listener
        from jarvis.core.bus import EventBus

        cfg = Config({"wake": {"enabled": False}, "audio": {
            "sample_rate": 16000, "silence_seconds": 1.0,
            "silence_rms": 0.02, "max_utterance_seconds": 10,
        }})
        listener = Listener(cfg, EventBus(), State())
        listener.begin_capture()
        finalized: list[bool] = []
        listener._finalize = lambda long=False: finalized.append(long)

        rng = np.random.default_rng(1)
        speech = [(rng.normal(0, 0.10, 512) * 32768).astype(np.int16) for _ in range(63)]
        hum = [(rng.normal(0, 0.06, 512) * 32768).astype(np.int16) for _ in range(63)]
        blocks = 0
        for block in speech + hum:
            blocks += 1
            listener._record(block, block.astype(np.float32) / 32768.0)
            if finalized:
                break

        self.assertEqual(finalized, [False], "must end on silence, not the max-length cap")
        self.assertLess(blocks * 512 / 16000, 6.0)


class PromptSafetyTest(unittest.TestCase):
    def test_prompt_allows_native_tool_json(self):
        from types import SimpleNamespace
        from jarvis.core.prompt import build_system_prompt

        ctx = SimpleNamespace(
            config=Config({"assistant": {"name": "Jarvis", "user_name": "boss"}}),
            memory=None, reminders=None, registry=_FakeRegistry([]),
        )
        prompt = build_system_prompt(ctx, tool_names=["get_time"])
        self.assertNotIn("NEVER output raw JSON", prompt)
        self.assertIn(
            "Always use the provided tools to accomplish tasks. "
            "Do not just say you will do something, execute the tool. "
            "After a tool executes, summarize the result for the user in plain English.",
            prompt)
        self.assertIn("ACTION FIRST", prompt)
        self.assertIn("open YouTube", prompt)
        self.assertLess(len(prompt), 1100)

    def test_tool_result_is_plain_prose(self):
        from jarvis.skills.base import Tool

        async def fn():
            return {"facts": ["likes spicy food", "lives in Pune"]}

        t = Tool(name="list_facts", description="list facts",
                 parameters={}, function=fn)
        import asyncio
        content, _speech, _meta = asyncio.run(t.execute())
        self.assertNotIn("{", content)
        self.assertIn("likes spicy food", content)


class CapabilitiesTest(unittest.TestCase):
    def test_capabilities_tool_is_registered(self):
        from jarvis.core.bus import EventBus
        from jarvis.core.state import State
        from jarvis.skills.registry import Context, ToolRegistry
        from jarvis.skills.info import register

        reg = ToolRegistry()
        register(Context(config=Config({}), bus=EventBus(), state=State(), brain=None), reg)
        tool = reg.get("list_capabilities")
        self.assertIsNotNone(tool)
        import asyncio
        text = asyncio.run(tool.run())
        self.assertIn("reminders", text.lower())
        self.assertIn("web", text.lower())

    def test_capabilities_is_always_on(self):
        from jarvis.core.router import CORE
        self.assertIn("list_capabilities", CORE)


class PiperVoiceTest(unittest.TestCase):
    def test_url_mapping(self):
        from pathlib import Path
        from jarvis.audio.tts import _piper_url

        p = Path("voices/en_US-lessac-high.onnx")
        self.assertTrue(_piper_url(p, ".onnx").endswith(
            "/en/en_US/lessac/high/en_US-lessac-high.onnx"))
        self.assertTrue(_piper_url(p, ".onnx.json").endswith(
            "/en/en_US/lessac/high/en_US-lessac-high.onnx.json"))

    def test_existing_voice_skips_download(self):
        import tempfile
        from pathlib import Path
        from jarvis.audio.tts import ensure_piper_voice

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "en_US-lessac-high.onnx"
            p.write_bytes(b"x")
            Path(str(p) + ".json").write_text("{}")
            cfg = Config({"tts": {"piper_voice": str(p)}})
            self.assertTrue(ensure_piper_voice(cfg))

    def test_config_uses_high_quality_voice(self):
        cfg = load_config()
        self.assertTrue(cfg.resolve("tts.piper_voice", "").endswith(
            "en_US-lessac-high.onnx"))


class ShutdownJoinTest(unittest.TestCase):
    def test_shutdown_swallows_keyboard_interrupt(self):
        from jarvis.core.assistant import Assistant

        a = Assistant.__new__(Assistant)
        a.proactive = mock.Mock()
        a.proactive.stop.side_effect = KeyboardInterrupt
        a.reminders = mock.Mock()
        a.listener = None
        a.tts = mock.Mock()
        a.hud = None
        # Must not propagate KeyboardInterrupt even if a stop hook raises one.
        a.shutdown()
        a.tts.shutdown.assert_called_once()

    def test_tts_shutdown_joins_worker(self):
        from jarvis.audio.tts import TTS
        from jarvis.core.bus import EventBus

        tts = TTS(Config({"tts": {"engines": ["sapi"]}}), EventBus(), State())
        tts.start()
        thread = tts._thread
        tts.shutdown()
        self.assertFalse(thread.is_alive())

    def test_listener_stop_joins_thread(self):
        from jarvis.audio.listener import Listener
        from jarvis.core.bus import EventBus

        listener = Listener(Config({"wake": {"enabled": False}}), EventBus(), State())
        listener._open_stream = lambda: None
        listener.start()
        thread = listener._thread
        listener.stop()
        self.assertFalse(thread.is_alive())


if __name__ == "__main__":
    unittest.main()
