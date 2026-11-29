"""Configuration loading with a nice dotted-attribute adapter."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class Config:
    """Thin wrapper around nested dicts exposing attribute + dotted access."""

    def __init__(self, data: dict):
        object.__setattr__(self, "_data", data)

    # -- data helpers -------------------------------------------------
    def raw(self) -> dict:
        return self._data

    def get(self, dotted: str, default=None):
        node = self._data
        for part in dotted.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif isinstance(node, (list, tuple)) and part.isdigit() and int(part) < len(node):
                node = node[int(part)]
            else:
                return default
        return node

    def get_typed(self, dotted: str, default):
        if self.get(dotted) is None:
            return default
        try:
            return type(default)(self.get(dotted))
        except (TypeError, ValueError):
            return default

    def resolve(self, dotted: str, default=None):
        """Like get() but expands env vars and ~ in string values."""
        val = self.get(dotted, default)
        if isinstance(val, str):
            val = os.path.expandvars(os.path.expanduser(val))
        return val

    # -- attribute access --------------------------------------------
    def __getattr__(self, name: str):
        return Config(self._data[name]) if isinstance(self._data.get(name), dict) else self._data.get(name)

    def __getitem__(self, key):
        return self._data[key]

    def __contains__(self, key):
        return key in self._data

    def __repr__(self):
        return f"Config({self._data!r})"

    def __deepcopy__(self, memo):
        return Config(copy.deepcopy(self._data, memo))


def load_config(path: Path | str | None = None) -> Config:
    """Load config.yaml, optionally overridden by environment variables
    prefixed with JARVIS_ (dotted keys, e.g. JARVIS_LLM_TEMPERATURE)."""
    path = Path(path or DEFAULT_CONFIG_PATH)
    data = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    # Environment overrides.  Match against known dotted leaves first so
    # JARVIS_LLM_BRAIN_MODEL -> llm.brain_model (not llm.brain.model), and
    # fall back to splitting at the first underscore for new keys.
    for key, value in os.environ.items():
        if key.startswith("JARVIS_"):
            _apply_env_override(data, key[len("JARVIS_"):], value)
    return Config(data)


def _apply_env_override(data: dict, suffix: str, value: str) -> None:
    wanted = suffix.upper()
    target = next((path for path in _leaf_paths(data)
                   if path.upper().replace(".", "_") == wanted), None)
    if target:
        parts = target.split(".")
    else:
        section, _, name = suffix.lower().partition("_")
        if not name:
            return
        parts = [section, name]
    node = data
    for part in parts[:-1]:
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            return
        node = child
    node[parts[-1]] = _coerce_env(value)


def _leaf_paths(data: dict, prefix: str = ""):
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            yield from _leaf_paths(value, path)
        else:
            yield path


def _coerce_env(value: str):
    low = value.lower()
    if low in ("true", "1", "yes", "on"):
        return True
    if low in ("false", "0", "no", "off"):
        return False
    if low in ("none", "null"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value