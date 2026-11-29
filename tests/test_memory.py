"""Phase 1 regression tests: memory backfill and turn-aware trimming."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from jarvis.config import Config
from jarvis.core.memory import Conversation, MemoryStore


class MemoryBackfillTest(unittest.TestCase):
    def test_semantic_search_backfills_missing_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config({"memory": {"data_dir": tmp, "facts_file": "facts.json"}})
            store = MemoryStore(config)
            store.remember("User said: I like spicy food", category="event")
            store.remember("I said: Noted.", category="event")

            def fake_embed(texts):
                out = []
                for text in texts:
                    if "spicy" in text or "talk" in text:
                        out.append([1.0, 0.0])
                    else:
                        out.append([0.0, 1.0])
                return out

            hits = store.semantic_search(
                "what did we talk about earlier", fake_embed, topk=4)

            self.assertIn("User said: I like spicy food", hits)
            self.assertTrue(all(entry.embedding for entry in store.entries))

            saved = json.loads(Path(store.memories_file).read_text(encoding="utf-8"))
            self.assertTrue(all(entry["embedding"] for entry in saved["entries"]))


class MemoryQueryVectorTest(unittest.TestCase):
    def test_semantic_search_uses_supplied_query_vector(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config({"memory": {"data_dir": tmp, "facts_file": "facts.json"}})
            store = MemoryStore(config)
            store.remember("alpha", category="event", embedding=[1.0, 0.0])

            def fail_if_called(_texts):
                raise AssertionError("query was embedded again")

            hits = store.semantic_search(
                "ignored", fail_if_called, query_vector=[1.0, 0.0])

            self.assertEqual(hits, ["alpha"])


class ConversationTrimTest(unittest.TestCase):
    def test_trim_keeps_whole_turn_groups_and_caps_messages(self):
        conversation = Conversation(max_turns=2)
        for i in range(5):
            conversation.messages.extend([
                {"role": "user", "content": f"u{i}"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}"}]},
                {"role": "tool", "name": "test_tool", "content": f"result {i}"},
                {"role": "assistant", "content": f"a{i}"},
            ])

        conversation._trim()

        self.assertLessEqual(len(conversation.messages), 6)
        self.assertEqual(
            sum(1 for message in conversation.messages if message["role"] == "user"), 1)
        self.assertEqual(conversation.messages[0]["role"], "user")
        self.assertEqual(conversation.messages[-1]["content"], "a4")
        for index, message in enumerate(conversation.messages):
            if message["role"] == "tool":
                self.assertGreater(index, 0)
                self.assertEqual(conversation.messages[index - 1]["role"], "assistant")

    def test_trim_drops_orphaned_leading_tool_messages(self):
        conversation = Conversation(max_turns=12)
        conversation.messages[:] = [
            {"role": "tool", "name": "old_tool", "content": "orphan"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]

        conversation._trim()

        self.assertEqual(conversation.messages[0]["role"], "user")
        self.assertEqual(len(conversation.messages), 2)


if __name__ == "__main__":
    unittest.main()
