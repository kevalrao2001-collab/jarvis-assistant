"""Routes each user turn to a relevant subset of tools.

Sending all skill schemas to a local model is slow (huge prompt) and can
confuse smaller models.  We embed the query and each tool description with
the local embedding model, then keep the top-K most relevant tools plus a
small always-on core.
"""
from __future__ import annotations

import threading

import numpy as np

from jarvis.logging_setup import get_logger

log = get_logger("core.router")

CORE = {
    "get_time", "web_search", "wikipedia_summary", "set_reminder", "list_reminders",
    "cancel_reminder", "remember_fact", "recall", "launch_app", "system_status",
    "read_news", "get_weather", "run_shell_command", "open_website",
}


class ToolRouter:
    def __init__(self, brain, registry):
        self.brain = brain
        self.registry = registry
        self._names: list[str] = []
        self._vecs: np.ndarray | None = None
        self._lock = threading.Lock()

    def _ensure(self) -> bool:
        if self._vecs is not None:
            return True
        with self._lock:
            if self._vecs is not None:
                return True
            tools = self.registry.all()
            if not tools:
                return False
            texts = [f"{t.name}: {t.description}" for t in tools]
            try:
                vecs = self.brain.embed_text(texts)
            except Exception:
                return False
            if not vecs or any(not v for v in vecs):
                return False
            arr = np.asarray(vecs, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            self._vecs = arr / (norms + 1e-9)
            self._names = [t.name for t in tools]
            return True

    def warm(self) -> bool:
        """Precompute tool-description embeddings for the first real turn."""
        return self._ensure()

    def select(self, query: str, k: int = 14, recent: set[str] | None = None,
               query_vector: list[float] | None = None) -> list:
        tools = self.registry.all()
        recent = recent or set()
        if not self._ensure() or not query.strip():
            return tools
        try:
            if query_vector is None:
                q = self.brain.embed_text([query])
                if not q or not q[0]:
                    return tools
                qv = np.asarray(q[0], dtype=np.float32)
            else:
                qv = np.asarray(query_vector, dtype=np.float32)
            qv = qv / (np.linalg.norm(qv) + 1e-9)
            sims = self._vecs @ qv
        except Exception:
            return tools

        order = np.argsort(-sims)
        chosen: list[str] = []
        for idx in order:
            name = self._names[int(idx)]
            if name not in chosen:
                chosen.append(name)
            if len(chosen) >= k:
                break
        keep = set(chosen) | CORE | recent
        return [t for t in tools if t.name in keep]

    def schemas(self, query: str, recent: set[str] | None = None,
                query_vector: list[float] | None = None) -> list[dict]:
        return [t.to_openai() for t in self.select(
            query, recent=recent, query_vector=query_vector)]