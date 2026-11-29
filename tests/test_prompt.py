"""Phase 2 regression test: the prompt only advertises selected tools."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from jarvis.config import Config
from jarvis.core.prompt import build_system_prompt


class _FakeRegistry:
    def names(self):
        return ["alpha", "beta"]


class PromptToolListTest(unittest.TestCase):
    def _ctx(self):
        return SimpleNamespace(
            config=Config({"assistant": {"name": "Jarvis", "user_name": "boss"}}),
            memory=None,
            reminders=None,
            registry=_FakeRegistry(),
        )

    def test_selected_tools_only(self):
        prompt = build_system_prompt(self._ctx(), tool_names=["get_time"])
        self.assertIn("get_time", prompt)
        self.assertNotIn("web_search", prompt)
        self.assertNotIn("alpha", prompt)
        self.assertNotIn("beta", prompt)

    def test_default_still_lists_registry_tools(self):
        prompt = build_system_prompt(self._ctx())
        self.assertIn("alpha", prompt)
        self.assertIn("beta", prompt)


if __name__ == "__main__":
    unittest.main()
