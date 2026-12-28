"""Rich terminal UI: live status line + colored event stream."""
from __future__ import annotations

import threading
import time

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from jarvis.logging_setup import get_logger

log = get_logger("ui.console")


class TextInput:
    """Read typed commands on a daemon thread.

    Audio, wake-word and TTS already run on their own threads; keeping stdin
    here means a blocked prompt can never stall them.
    """

    def __init__(self, console: Console | None = None):
        self.console = console or Console()

    def start(self, on_text, stop_event: threading.Event | None = None) -> threading.Thread:
        stop = stop_event or threading.Event()
        thread = threading.Thread(
            target=self.run, args=(on_text, stop),
            name="text-input", daemon=True,
        )
        thread.start()
        return thread

    def run(self, on_text, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            try:
                line = Prompt.ask(
                    "[bold cyan]You[/] [dim]›[/] ", console=self.console)
            except (KeyboardInterrupt, EOFError):
                # Ctrl+C / closed stdin: let the main thread shut everything down.
                stop_event.set()
                return
            line = (line or "").strip()
            if not line:
                continue
            try:
                on_text(line)
            except Exception:
                log.exception("typed command failed")
            if stop_event.is_set():
                return


class ConsoleUI:
    def __init__(self, config, bus, state):
        self.config = config
        self.bus = bus
        self.state = state
        self.console = Console()
        self._last_status = ""
        self._wire()

    # ------------------------------------------------------------------
    def banner(self, tools: int, models: list[str], voice: bool = True) -> None:
        c = self.console
        hint = (f'Say "{self.config.wake.word}" to wake me, press '
                f"{self.config.hotkeys.listen} to talk, or type below and press Enter. "
                f"{self.config.hotkeys.interrupt} interrupts me."
                if voice else "Type a message and press Enter. Voice input is disabled.")
        c.print(Panel.fit(
            f"[bold cyan]{self.config.assistant.name}[/] online — "
            f"[green]{tools}[/] skills, brain [yellow]{self.config.llm.brain_model}[/]\n"
            f"[dim]{hint}[/]",
            title="JARVIS", border_style="cyan"))

    def _wire(self) -> None:
        self.bus.subscribe("wake:detected", self.on_wake)
        self.bus.subscribe("listener:capture", self.on_capture)
        self.bus.subscribe("user:said", self.on_user)
        self.bus.subscribe("assistant:said", self.on_assistant)
        self.bus.subscribe("assistant:thinking", self.on_thinking)
        self.bus.subscribe("tool:call", self.on_tool)
        self.bus.subscribe("tool:result", self.on_tool_result)
        self.bus.subscribe("proactive:speak", self.on_proactive)
        self.bus.subscribe("skill:load_error", self.on_skill_error)

    # -- handlers ------------------------------------------------------
    def on_wake(self, word="", **kw):
        self._print("✦", f"wake word '{word}'", "magenta")

    def on_capture(self, source="", **kw):
        self._print("●", "listening...", "green")

    def on_user(self, text="", **kw):
        self._print("you", text, "bold white")

    def on_thinking(self, preview="", **kw):
        self._print("…", preview or "thinking", "yellow")

    def on_assistant(self, text="", **kw):
        self._print(self.config.assistant.name, text, "bold cyan")

    def on_tool(self, name="", args=None, **kw):
        self._print("⚙", f"{name}({_short(args)})", "blue")

    def on_tool_result(self, name="", result="", **kw):
        self._print("↳", f"{name} → {_short(result, 140)}", "dim blue")

    def on_proactive(self, text="", source="", **kw):
        self._print("◈", f"[proactive:{source}] {text}", "bright_magenta")

    def on_skill_error(self, module="", error="", **kw):
        self._print("!", f"skill {module} failed: {error}", "red")

    # ------------------------------------------------------------------
    def _print(self, who: str, text: str, style: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.console.print(f"[dim]{ts}[/] [{style}]{who}[/] [dim]›[/] {text}")

    def status(self) -> str:
        s = self.state.snapshot()
        if s.get("speaking"):
            return "speaking"
        if s.get("processing"):
            return "thinking"
        if s.get("listening"):
            return "listening"
        if s.get("muted"):
            return "muted"
        return "idle"

    def table_status(self) -> Table:
        s = self.state.snapshot()
        t = Table.grid(padding=(0, 2))
        t.add_column(style="dim")
        t.add_column()
        t.add_row("state", self.status())
        t.add_row("muted", str(s.get("muted")))
        t.add_row("idle", f"{self.state.idle_seconds:.0f}s")
        return t

    def start_text_input(self, on_text,
                         stop_event: threading.Event | None = None) -> threading.Thread:
        """Start the background typed-command reader (voice + text mode)."""
        return TextInput(self.console).start(on_text, stop_event)

    def text_input_loop(self, on_text,
                        stop_event: threading.Event | None = None) -> None:
        """Backwards-compatible blocking wrapper around :class:`TextInput`."""
        TextInput(self.console).run(on_text, stop_event or threading.Event())


def _short(value, limit: int = 90) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    text = text.replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"