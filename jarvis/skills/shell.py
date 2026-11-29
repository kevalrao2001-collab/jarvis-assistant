"""Shell skill with a safety policy engine.

Dangerous commands require the user to confirm; the model is told to ask
for confirmation and then call again with confirmed=true.  A hard blocklist
can never run.
"""
from __future__ import annotations

import re
import subprocess

from jarvis.skills import util
from jarvis.skills.base import tool
from jarvis.skills.registry import Context

# Never allowed, even with confirmation.
BLOCKLIST = [
    r"format\s+[a-z]:", r"diskpart", r"del\s+/[sf]\s+[a-z]:\\?\s*$",
    r"rm\s+-rf\s+/\s*$", r"cipher\s+/w", r"vssadmin\s+delete",
    r"bcdedit", r"reg\s+delete\s+hklm", r"takeown\s+/f\s+c:\\windows",
]

# Require explicit user confirmation.
DANGEROUS = [
    r"\brm\b", r"\bdel\b", r"\brmdir\b", r"\brd\b", r"remove-item",
    r"\bformat\b", r"\bshutdown\b", r"\brestart-computer\b", r"\bstop-computer\b",
    r"taskkill\s+/f", r"\bkill\b", r"set-executionpolicy", r"\bnetsh\b",
    r"reg\s+(add|delete)", r"\bschtasks\b", r"sc\s+(config|stop|delete)",
]


def register(ctx: Context, reg) -> None:
    @tool("run_shell_command",
          "Run a PowerShell command and capture output. Destructive commands require "
          "confirm=true after asking the user.")
    async def run_shell_command(command: str, confirmed: bool = False):
        if not ctx.config.get_typed("skills.shell_enabled", True):
            return "Shell access is disabled in my configuration."

        low = command.lower()
        for pat in BLOCKLIST:
            if re.search(pat, low):
                return "I will not run that command — it's on my hard blocklist for safety."

        dangerous = any(re.search(p, low) for p in DANGEROUS)
        if dangerous and ctx.config.get_typed("skills.shell_confirm_unsafe", True) and not confirmed:
            return ("That command looks potentially destructive. Ask the user to confirm out loud, "
                    "then call run_shell_command again with confirmed=true. Command: " + command)

        try:
            p = subprocess.run(["powershell", "-NoProfile", "-Command", command],
                               capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return "The command timed out after 60 seconds."
        except Exception as exc:
            return f"Command failed to start: {exc}"
        out = (p.stdout or "").strip()
        err = (p.stderr or "").strip()
        return {"exit_code": p.returncode,
                "stdout": out[:4000],
                "stderr": err[:2000] or None}

    @tool("get_installed_apps", "List shortcuts/executables available in the Start Menu (to know what can be launched).")
    async def get_installed_apps(filter: str = ""):
        import os
        roots = [
            r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs",
            os.path.expandvars(r"%APPDATA%\Microsoft\Windows\Start Menu\Programs"),
        ]
        names = []
        for root in roots:
            for dirpath, _dirs, files in os.walk(root):
                for f in files:
                    if f.lower().endswith(".lnk"):
                        name = f[:-4]
                        if not filter or filter.lower() in name.lower():
                            names.append(name)
        return {"apps": sorted(set(names))[:60]}

    reg.add(run_shell_command); reg.add(get_installed_apps)