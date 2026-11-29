"""Phase 3 regression tests: JARVIS_* env overrides map to nested config keys."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jarvis.config import load_config


class EnvOverrideTest(unittest.TestCase):
    def _load(self, yaml_text: str, env: dict):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(yaml_text, encoding="utf-8")
            with mock.patch.dict(os.environ, env, clear=False):
                return load_config(path)

    def test_underscore_in_key_name_is_not_a_nested_dict(self):
        cfg = self._load(
            "llm:\n  brain_model: original\nassistant:\n  proactivity: 0.6\n",
            {
                "JARVIS_LLM_BRAIN_MODEL": "qwen2.5:7b",
                "JARVIS_ASSISTANT_PROACTIVITY": "0.8",
            },
        )
        self.assertEqual(cfg.llm.brain_model, "qwen2.5:7b")
        self.assertEqual(cfg.assistant.proactivity, 0.8)

    def test_three_level_key_matches_known_leaf(self):
        cfg = self._load(
            "llm:\n  timeouts:\n    chat: 240\n",
            {"JARVIS_LLM_TIMEOUTS_CHAT": "123"},
        )
        self.assertEqual(cfg.llm.timeouts.chat, 123)

    def test_unknown_key_falls_back_to_first_underscore(self):
        cfg = self._load(
            "assistant:\n  name: Jarvis\n",
            {"JARVIS_CUSTOM_FLAG": "yes"},
        )
        self.assertTrue(cfg.custom.flag)


if __name__ == "__main__":
    unittest.main()
