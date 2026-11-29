"""Shared helpers used by skills (Windows-focused)."""
from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import psutil


def foreground_window() -> str:
    """Name of the currently focused window (best effort)."""
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value.strip()
    except Exception:
        return ""


def process_list() -> list[dict]:
    procs = []
    for p in psutil.process_iter(["pid", "name", "cpu_percent", "memory_percent"]):
        try:
            procs.append({"pid": p.info["pid"], "name": p.info["name"],
                          "cpu": round(p.info["cpu_percent"] or 0.0, 1),
                          "mem": round(p.info["memory_percent"] or 0.0, 1)})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return procs


def find_executable(app: str, apps_cfg: dict) -> str | None:
    """Find a launchable path for an app name using `where` + config hints."""
    app_l = app.lower()
    candidates = []
    for key in ("browser", "editor", "terminal"):
        for alias in apps_cfg.get(key, []):
            if app_l in alias.lower():
                candidates.append(alias)
    if candidates:
        return candidates[0]
    from shutil import which
    hit = which(app)
    if hit:
        return hit
    for root in (r"C:\Program Files", r"C:\Program Files (x86)"):
        for d in os.listdir(root + "\\" + app.title()):
            hit = which(d)
            if hit:
                return hit
    return None


def browse_folder(path: Path) -> None:
    os.startfile(str(path))  # noqa: S606 — opening a folder is intended


def open_with_default(path) -> None:
    if isinstance(path, Path):
        path = str(path)
    os.startfile(path)  # noqa: S606


def run_detached(cmd: list[str], cwd: str | None = None) -> None:
    subprocess.Popen(cmd, cwd=cwd, shell=(os.name == "nt"),  # noqa: S602
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, close_fds=True)


def ps_run(script: str, timeout: int = 30) -> tuple[str, str]:
    p = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                       capture_output=True, text=True, timeout=timeout)
    return p.stdout.strip(), p.stderr.strip()