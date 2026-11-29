"""Memory system: short-term conversation context + long-term vector facts."""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from jarvis.config import Config
from jarvis.logging_setup import get_logger

log = get_logger("core.memory")


@dataclass
class Conversation:
    """Rolling window of OpenAI-style messages plus a system prompt."""

    system_prompt: str = ""
    messages: list[dict] = field(default_factory=list)
    max_turns: int = 12
    _token_estimate: int = 0

    def set_system(self, prompt: str) -> None:
        self.system_prompt = prompt

    def add(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})
        self._token_estimate += max(1, len(content) // 4)
        self._trim()

    def add_tool(self, name: str, content: str) -> None:
        self.messages.append({"role": "tool", "name": name, "content": content})

    def _trim(self) -> None:
        """Drop the oldest whole turn groups.

        A turn starts at a user message and includes the assistant reply plus
        any tool messages until the next user message.  We cap both the number
        of user turns and the total message count so tool-heavy histories
        cannot grow without bound.
        """
        if not self.messages:
            return

        groups: list[list[dict]] = []
        current: list[dict] = []
        for msg in self.messages:
            if msg.get("role") == "user" and current:
                groups.append(current)
                current = []
            current.append(msg)
        if current:
            groups.append(current)

        # Drop any leading assistant/tool messages left over from an older
        # trim; a valid history always starts with a user message.
        if groups and groups[0][0].get("role") != "user":
            groups.pop(0)

        max_turns = max(1, int(self.max_turns))
        max_messages = max_turns * 3
        total = sum(len(group) for group in groups)
        while groups and (len(groups) > max_turns or total > max_messages):
            total -= len(groups.pop(0))

        self.messages[:] = [msg for group in groups for msg in group]

    def as_messages(self) -> list[dict]:
        out = []
        if self.system_prompt:
            out.append({"role": "system", "content": self.system_prompt})
        out.extend(self.messages)
        return out

    def clear(self) -> None:
        self.messages.clear()
        self._token_estimate = 0

    def last_user(self) -> str:
        for m in reversed(self.messages):
            if m["role"] == "user":
                return m["content"]
        return ""


@dataclass
class MemoryEntry:
    id: str
    text: str
    embedding: list[float] | None
    ts: float
    category: str = "event"   # event | fact | preference


class MemoryStore:
    """Persistence + vector search for long-term memories."""

    def __init__(self, config: Config):
        self.config = config
        base = Path(config.resolve("memory.data_dir", str(Path(__file__).parent.parent / "data" / "memory")))
        base.mkdir(parents=True, exist_ok=True)
        self.base = base
        self.facts_file = base / (config.resolve("memory.facts_file", "facts.json"))
        self.memories_file = base / "memories.json"
        self._lock = threading.RLock()
        self.entries: list[MemoryEntry] = []
        self.facts: list[str] = []
        self._load()

    # -- io ------------------------------------------------------------
    def _load(self) -> None:
        try:
            if self.memories_file.exists():
                raw = json.loads(self.memories_file.read_text(encoding="utf-8"))
                self.entries = [MemoryEntry(**e) for e in raw.get("entries", [])]
        except (ValueError, TypeError):
            log.warning("memories.json unreadable, starting fresh")
        try:
            if self.facts_file.exists():
                self.facts = json.loads(self.facts_file.read_text(encoding="utf-8"))
        except (ValueError, TypeError):
            pass
        log.info("memory loaded: %d events, %d facts", len(self.entries), len(self.facts))

    def _save(self) -> None:
        try:
            payload = {"entries": [e.__dict__ for e in self.entries]}
            self.memories_file.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
            self.facts_file.write_text(json.dumps(self.facts, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
        except OSError as exc:
            log.warning("memory save failed: %s", exc)

    # -- facts -----------------------------------------------------------
    def add_fact(self, fact: str) -> None:
        fact = fact.strip()
        if not fact:
            return
        with self._lock:
            for existing in self.facts:
                if fact.lower() in existing.lower() or existing.lower() in fact.lower():
                    return  # near-duplicate
            self.facts.append(fact)
            if len(self.facts) > 400:
                self.facts = self.facts[-400:]
            self._save()

    def recent_facts(self, n: int = 6) -> list[str]:
        return list(reversed(self.facts[-n:]))

    # -- vector events ---------------------------------------------------
    def remember(self, text: str, category: str = "event",
                 embedding: list[float] | None = None) -> None:
        text = text.strip()
        if not text:
            return
        with self._lock:
            self.entries.append(MemoryEntry(
                id=f"{int(time.time())}-{len(self.entries)}",
                text=text, embedding=embedding, ts=time.time(), category=category,
            ))
            if len(self.entries) > 2000:
                del self.entries[: len(self.entries) - 2000]
            self._save()

    def semantic_search(self, query: str, embedder, topk: int = 4,
                        categories: set[str] | None = None,
                        query_vector: list[float] | None = None) -> list[str]:
        """Embed the query plus any missing entry embeddings, then rank.

        Conversation entries are stored without embeddings so the hot turn
        path does not pay for an extra embedding call.  The first recall
        backfills them in one batch and persists the vectors.  Pass
        ``query_vector`` when the caller already embedded the utterance.
        """
        with self._lock:
            entries = [e for e in self.entries
                       if not categories or e.category in categories]
        if not entries:
            return []

        missing = [e for e in entries if not e.embedding]
        if query_vector is None:
            vectors = embedder([query] + [e.text for e in missing])
            if not vectors or not vectors[0]:
                return []
            qvec = vectors[0]
            missing_vectors = vectors[1:]
        else:
            qvec = query_vector
            missing_vectors = embedder([e.text for e in missing]) if missing else []

        if missing and missing_vectors:
            with self._lock:
                changed = False
                for entry, vector in zip(missing, missing_vectors):
                    if vector:
                        entry.embedding = vector
                        changed = True
                if changed:
                    self._save()

        q = np.asarray(qvec, dtype=np.float32)
        if q.size == 0:
            return []
        q = q / (np.linalg.norm(q) + 1e-9)
        scored = []
        for e in entries:
            ev = e.embedding
            if not ev:
                continue
            v = np.asarray(ev, dtype=np.float32)
            v = v / (np.linalg.norm(v) + 1e-9)
            scored.append((float(v @ q), e.text))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [t for _, t in scored[:topk] if _ > 0.25]

    def all_of(self, category: str, n: int = 20) -> list[str]:
        return [e.text for e in self.entries if e.category == category][-n:]

    def shrink(self) -> None:
        """Drop events whose embedding is None (unusable)."""
        with self._lock:
            before = len(self.entries)
            self.entries = [e for e in self.entries if e.embedding]
            log.info("memory shrunk %d -> %d", before, len(self.entries))
            self._save()