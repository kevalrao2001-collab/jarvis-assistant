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

# Small always-on core (8) + top-K similarity (6) = 14 tools max per turn.
CORE_ORDER = (
    "get_time", "web_search", "set_reminder", "recall", "remember_fact",
    "launch_app", "run_shell_command", "list_capabilities",
)
CORE = set(CORE_ORDER)
SIM_K = 6
MAX_TOOLS = 14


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

    def _bounded(self, tools: list) -> list:
        """Cap the payload even when routing/embeddings are unavailable."""
        by_name = {t.name: t for t in tools}
        ordered = [n for n in CORE_ORDER if n in by_name]
        ordered += [t.name for t in tools if t.name not in ordered]
        return [by_name[n] for n in ordered[:MAX_TOOLS]]

    def select(self, query: str, k: int = SIM_K, recent: set[str] | None = None,
               query_vector: list[float] | None = None) -> list:
        tools = self.registry.all()
        recent = recent or set()
        if not self._ensure() or not query.strip():
            return self._bounded(tools)
        try:
            if query_vector is None:
                q = self.brain.embed_text([query])
                if not q or not q[0]:
                    return self._bounded(tools)
                qv = np.asarray(q[0], dtype=np.float32)
            else:
                qv = np.asarray(query_vector, dtype=np.float32)
            qv = qv / (np.linalg.norm(qv) + 1e-9)
            sims = self._vecs @ qv
        except Exception:
            return self._bounded(tools)

        chosen: list[str] = []
        for idx in np.argsort(-sims):
            name = self._names[int(idx)]
            if name not in chosen:
                chosen.append(name)
            if len(chosen) >= k:
                break

        # Core first, then similarity, then recently-used tools needed for
        # follow-up tool rounds. Hard cap keeps the prefill cost predictable.
        keep: list[str] = []
        for name in (*CORE_ORDER, *chosen, *sorted(recent)):
            if name not in keep:
                keep.append(name)
        keep = keep[:MAX_TOOLS]
        by_name = {t.name: t for t in tools}
        return [by_name[n] for n in keep if n in by_name]

    def schemas(self, query: str, recent: set[str] | None = None,
                query_vector: list[float] | None = None) -> list[dict]:
        return [t.to_openai() for t in self.select(
            query, recent=recent, query_vector=query_vector)]