"""JARVIS's brain: talks to Ollama, streams replies and calls tools."""
from __future__ import annotations

import json
import time
from typing import Callable, Iterable

import requests

from jarvis.config import Config
from jarvis.logging_setup import get_logger

log = get_logger("core.brain")


class Brain:
    def __init__(self, config: Config):
        self.config = config
        self.base = config.resolve("llm.host", "http://localhost:11434").rstrip("/")

    # ------------------------------------------------------------------
    def ping(self, timeout: float = 3) -> bool:
        try:
            r = requests.get(f"{self.base}/api/tags", timeout=timeout)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def models(self) -> list[dict]:
        try:
            return requests.get(f"{self.base}/api/tags", timeout=10).json().get("models", [])
        except requests.RequestException:
            return []

    # ------------------------------------------------------------------
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        model: str | None = None,
        on_token: Callable[[str], None] | None = None,
        signal: Callable[[], bool] | None = None,
        temperature: float | None = None,
    ) -> dict:
        """One shot of chat.

        Returns the assistant message dict, which may contain ``tool_calls``.
        The orchestrator is responsible for looping tool calls.
        """
        model = model or self.config.llm.brain_model
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature if temperature is not None else self.config.llm.temperature,
                "top_k": self.config.llm.top_k,
                "top_p": self.config.llm.top_p,
                "num_ctx": self.config.get_typed("llm.num_ctx", 4096),
                "num_thread": self.config.get_typed("llm.num_threads", 8),
            },
            "keep_alive": -1,   # keep chat + embedding models resident together
        }
        if tools is not None:
            payload["tools"] = tools

        headers = {"Content-Type": "application/json"}
        url = f"{self.base}/api/chat"
        timeout = self.config.get_typed("llm.timeouts.chat", 180)
        assistant = {"role": "assistant", "content": ""}
        tool_calls: list[dict] = []

        # Minified wire payload: requests' json= uses spaced separators, which
        # wastes hundreds of characters on every tool-heavy turn.
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

        # Prompt size diagnostics
        prompt_chars = sum(len(m.get("content", "")) for m in messages)
        tool_chars = len(json.dumps(tools or [], separators=(",", ":")))
        log.info(
            "ollama chat model=%s prompt_chars=%d (~%d tokens) tool_chars=%d "
            "num_ctx=%s num_thread=%s",
            model, prompt_chars, prompt_chars // 4, tool_chars,
            payload["options"]["num_ctx"], payload["options"]["num_thread"])

        t_start = time.time()
        t_first_token: float | None = None
        try:
            with requests.post(url, data=body.encode("utf-8"), headers=headers,
                               stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines(decode_unicode=True):
                    if signal and signal():
                        log.info("generation aborted by signal")
                        break
                    if not line:
                        continue
                    try:
                        node = json.loads(line)
                    except (ValueError, json.JSONDecodeError):
                        continue
                    msg = node.get("message") or {}
                    if msg.get("content"):
                        if t_first_token is None:
                            t_first_token = time.time()
                            log.info("ollama first token after %.1fs", t_first_token - t_start)
                        assistant["content"] += msg["content"]
                        if on_token:
                            on_token(msg["content"])
                    if msg.get("tool_calls"):
                        tool_calls.extend(msg["tool_calls"])
                    if node.get("done"):
                        break
        except requests.exceptions.RequestException as exc:
            detail = ""
            resp = getattr(exc, "response", None)
            if resp is not None:
                try:
                    detail = resp.text[:400]
                except Exception:
                    detail = ""
            log.error("ollama chat failed: %s %s", exc, detail)
            assistant["content"] = assistant["content"] or f"(I couldn't reach my brain: {exc})"
            assistant["error"] = str(exc)

        t_total = time.time() - t_start
        n_chars = len(assistant.get("content", "") or "")
        log.info(
            "ollama chat done in %.1fs (first_token=%.1fs, reply_chars=%d, tok/s≈%.1f)",
            t_total,
            t_first_token - t_start if t_first_token is not None else -1,
            n_chars,
            n_chars / t_total if t_total > 0 else 0,
        )

        if tool_calls:
            assistant["tool_calls"] = tool_calls
        return assistant

    def generate(self, prompt: str, model: str | None = None,
                 system: str | None = None, temperature: float = 0.5,
                 max_tokens: int = 200) -> str:
        """Non-streaming one-shot generation (used by proactive engine)."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": model or self.config.llm.quick_model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": self.config.get_typed("llm.num_ctx", 4096),
                "num_thread": self.config.get_typed("llm.num_threads", 8),
            },
            "keep_alive": -1,
        }
        try:
            r = requests.post(
                f"{self.base}/api/chat",
                data=json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                timeout=self.config.get_typed("llm.timeouts.chat", 180))
            r.raise_for_status()
            return (r.json().get("message") or {}).get("content", "").strip()
        except requests.RequestException as exc:
            log.error("generate failed: %s", exc)
            return ""

    # ------------------------------------------------------------------
    def embed_text(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        """Embed texts via Ollama (bge-m3)."""
        model = model or self.config.llm.embedding_model
        payload = {"model": model, "input": texts, "keep_alive": -1}
        try:
            r = requests.post(f"{self.base}/api/embed", json=payload,
                              timeout=self.config.get_typed("llm.timeouts.embed", 60))
            r.raise_for_status()
            data = r.json()
            if data.get("embeddings"):
                return data["embeddings"]
            # fall back to legacy endpoint
            out = []
            for t in texts:
                rr = requests.post(f"{self.base}/api/embeddings",
                                   json={"model": model, "prompt": t, "keep_alive": -1},
                                   timeout=60)
                out.append(rr.json()["embedding"])
            return out
        except requests.RequestException as exc:
            log.error("embed failed: %s", exc)
            return [[] for _ in texts]

    def describe_image(self, image_path: str, prompt: str) -> str:
        """Optional vision: ask the llava model about a screenshot."""
        import base64
        with open(image_path, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode()
        payload = {
            "model": self.config.llm.vision_model,
            "messages": [{"role": "user", "content": prompt, "images": [b64]}],
            "stream": False,
            "options": {"temperature": 0.3},
        }
        try:
            r = requests.post(f"{self.base}/api/chat", json=payload, timeout=120)
            r.raise_for_status()
            return (r.json().get("message") or {}).get("content", "").strip()
        except requests.RequestException as exc:
            log.error("vision failed: %s", exc)
            return ""