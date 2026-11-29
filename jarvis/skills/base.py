"""Skill (tool) primitives with automatic JSON-schema generation."""
from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, get_args, get_origin, get_type_hints

_PY2JSON = {
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "list": "array",
    "Any": "string",
}


def _py_to_json(t) -> dict:
    origin = get_origin(t)
    if origin is not None:
        args = get_args(t)
        if origin in (list, set, tuple):
            return {"type": "array", "items": _py_to_json(args[0]) if args else {"type": "string"}}
        if origin is (dict,):
            return {"type": "object"}
    return {"type": _PY2JSON.get(getattr(t, "__name__", "string"), "string")}


def _plain(value: Any) -> str:
    """Render a tool result value as readable prose instead of JSON."""
    if isinstance(value, (list, tuple)):
        return ", ".join(_plain(v) for v in value)
    if isinstance(value, dict):
        return "; ".join(f"{k}: {_plain(v)}" for k, v in value.items())
    return str(value)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    function: Callable[..., Awaitable[Any]]
    requires_alignment: str = ""   # e.g. "user_consent", "shell" triggers confirmation ui

    def to_openai(self) -> dict:
        # Compact descriptions: the whole schema is prefilled by the CPU on
        # every turn, so whitespace and long prose cost real latency.
        desc = " ".join(self.description.split())[:160]
        props = self.parameters.get("properties", {})
        required = self.parameters.get("required", [])
        params: dict = {"type": "object"}
        if props:
            params["properties"] = props
        if required:
            params["required"] = required
        return {
            "type": "function",
            "function": {"name": self.name, "description": desc, "parameters": params},
        }

    async def execute(self, **kwargs) -> tuple[str, str | None, dict]:
        """Run the tool.

        Returns ``(content_for_model, speech_override, meta)`` where
        ``speech_override`` is text Jarvis should say verbatim (optional) and
        ``meta`` holds reserved keys like ``suggestion``.
        """
        try:
            result = await self.function(**kwargs)
        except Exception as exc:
            return f"error: {type(exc).__name__}: {exc}", None, {}

        meta, speech = {}, None
        if isinstance(result, dict):
            meta = {k: v for k, v in result.items() if k in ("suggestion", "display")}
            speech = result.get("speech")
            body = {k: v for k, v in result.items() if k not in ("speech", "suggestion")}
            if speech and not body:
                return str(speech), speech, meta
            # Feed the model plain prose, not JSON wrappers it might echo aloud.
            content = ("; ".join(f"{k}: {_plain(v)}" for k, v in body.items())
                       if body else str(speech or "done"))
            return content, (str(speech) if speech else None), meta
        if result is None:
            return "done", None, meta
        if isinstance(result, (list, tuple)):
            return json.dumps(result, ensure_ascii=False, default=str), None, meta
        return str(result), None, meta

    async def run(self, **kwargs) -> str:
        """Execute and coerce result to a string fit for the LLM."""
        content, _speech, _meta = await self.execute(**kwargs)
        return content


def make_schema(fn: Callable) -> dict:
    """Build a JSON schema from a function's annotated signature."""
    hints = get_type_hints(fn, include_extras=False)
    sig = inspect.signature(fn)
    props, required = {}, []
    for name, param in sig.parameters.items():
        if name in ("self", "ctx"):
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        ann = hints.get(name, str)
        schema = _py_to_json(ann)
        if param.default is not inspect.Parameter.empty:
            schema["default"] = param.default
        else:
            required.append(name)
        # extract a human hint from comments/annotation extras
        props[name] = schema
    return {"type": "object", "properties": props, "required": required}


def tool(name: str, description: str):
    """Decorator: register async function as a Tool."""
    def deco(fn: Callable[..., Awaitable[Any]]) -> Tool:
        return Tool(name=name, description=description,
                    parameters=make_schema(fn), function=fn)
    return deco


def result_to_speech(result: Any) -> str:
    """Give tools a way to control what Jarvis *says* vs what the model sees.

    A tool may return a special dict:
        {"speech": "...", "note": "..."}  -> speech is spoken verbatim,
                                             note is hidden from model > 0 tokens.
    """
    if isinstance(result, dict) and "speech" in result:
        return str(result["speech"])
    return ""