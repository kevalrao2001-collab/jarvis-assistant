"""Tool registry + shared context handed to every skill."""
from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass, field

from jarvis.skills.base import Tool


@dataclass
class Context:
    """Everything a skill might need, wired at startup."""
    config: object = None
    bus: object = None
    state: object = None
    brain: object = None
    memory: object = None
    tts: object = None
    listener: object = None
    reminders: object = None
    prompt: object = None

    def speak(self, text: str, interrupt: bool = True) -> None:
        if self.tts:
            self.tts.speak(text, interrupt=interrupt)


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def add(self, t: Tool) -> None:
        self._tools[t.name] = t

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def openai_schemas(self) -> list[dict]:
        return [t.to_openai() for t in self._tools.values()]

    def names(self) -> list[str]:
        return sorted(self._tools)


def build_registry(ctx: Context) -> ToolRegistry:
    """Auto-discover skill modules under jarvis.skills and register their tools."""
    import jarvis.skills as skills_pkg

    reg = ToolRegistry()
    seen = set()
    for mod in pkgutil.iter_modules(skills_pkg.__path__):
        if mod.name.startswith("_") or mod.name == "base":
            continue
        if mod.name in seen:
            continue
        seen.add(mod.name)
        if mod.name in ("registry", "util"):
            continue
        try:
            module = importlib.import_module(f"jarvis.skills.{mod.name}")
        except Exception as exc:
            ctx.bus.emit("skill:load_error", module=mod.name, error=str(exc))
            continue
        register = getattr(module, "register", None)
        try:
            if register:
                register(ctx, reg)
        except Exception as exc:
            ctx.bus.emit("skill:register_error", module=mod.name, error=str(exc))
    return reg