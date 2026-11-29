"""Phase 2 regression tests: router warm-up and precomputed query vectors."""
from __future__ import annotations

import unittest

from jarvis.core.router import ToolRouter


class _FakeBrain:
    def __init__(self):
        self.calls = []

    def embed_text(self, texts):
        self.calls.append(list(texts))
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


class RouterWarmTest(unittest.TestCase):
    def test_warm_precomputes_and_query_vector_skips_embedding(self):
        brain = _FakeBrain()
        router = ToolRouter(brain, _FakeRegistry(["alpha", "beta"]))

        self.assertTrue(router.warm())
        self.assertEqual(len(brain.calls), 1)

        schemas = router.schemas("hello", query_vector=[1.0, 0.0])

        self.assertEqual(len(brain.calls), 1)
        self.assertEqual(
            {schema["function"]["name"] for schema in schemas},
            {"alpha", "beta"},
        )


if __name__ == "__main__":
    unittest.main()
