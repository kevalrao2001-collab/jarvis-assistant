"""Unified logging setup for JARVIS."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

_LOGS_ENV = str(Path(__file__).resolve().parent.parent / "jarvis")
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

_FORMAT = "%(asctime)s %(levelname)-7s [%(name)s] %(message)s"


def setup_logging(level: int = logging.INFO, filename: str = "jarvis.log") -> None:
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(level)
    console.setFormatter(logging.Formatter(_FORMAT))

    file = logging.FileHandler(LOG_DIR / filename, encoding="utf-8")
    file.setLevel(level)
    file.setFormatter(logging.Formatter(_FORMAT))

    root.addHandler(console)
    root.addHandler(file)

    # quieten noisy third-party libs
    for noisy in ("httpx", "httpcore", "urllib3", "openwakeword", "faster_whisper", "piper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"jarvis.{name}")