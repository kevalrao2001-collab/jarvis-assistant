"""The orchestrator: wires every subsystem together and runs the turn loop."""
from __future__ import annotations

import asyncio
import re
import threading
import time

import keyboard

from jarvis.audio.listener import Listener
from jarvis.audio.tts import TTS
from jarvis.config import Config
from jarvis.core.brain import Brain
from jarvis.core.bus import EventBus
from jarvis.core.memory import Conversation, MemoryStore
from jarvis.core.prompt import build_memory_context, build_system_prompt
from jarvis.core.state import State
from jarvis.logging_setup import get_logger
from jarvis.proactive.engine import ProactiveEngine
from jarvis.skills.registry import Context, build_registry

log = get_logger("core.assistant")

MAX_TOOL_ROUNDS = 6
_SENTENCE = re.compile(r"(?<=[.!?])\s+")

# Small models often answer capability questions from memory instead of
# calling the tool, so route these exact phrasings straight to it.
CAPABILITY_QUESTIONS = {
    "what can you do", "what can you do for me", "what all can you do",
    "what are your capabilities", "what skills do you have",
    "tell me what you can do", "list your capabilities", "capabilities",
    "your capabilities",
}
EXIT_COMMANDS = {"exit", "quit", "shutdown"}
_OPEN_COMMAND = re.compile(r"^(?:open|go to) (.*)", re.IGNORECASE)
_DOMAIN = re.compile(
    r"^(?:https?://|www\.|[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/|$))",
    re.IGNORECASE,
)
# Common bare names that should open a website rather than a local app.
WEBSITE_TARGETS = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "reddit": "https://www.reddit.com",
    "wikipedia": "https://www.wikipedia.org",
    "amazon": "https://www.amazon.com",
    "netflix": "https://www.netflix.com",
    "chatgpt": "https://chat.openai.com",
}


class Assistant:
    def __init__(self, config: Config, voice: bool = True):
        self.config = config
        self.voice = voice
        self.bus = EventBus()
        self.state = State()
        self.brain = Brain(config)
        self.memory = MemoryStore(config)
        self.tts = TTS(config, self.bus, self.state, enabled=voice)

        self.ctx = Context(
            config=config, bus=self.bus, state=self.state, brain=self.brain,
            memory=self.memory, tts=self.tts, reminders=None,
        )
        from jarvis.skills.reminders import RemindersManager
        self.reminders = RemindersManager(config)
        self.ctx.reminders = self.reminders
        self.registry = build_registry(self.ctx)
        self.ctx.registry = self.registry
        from jarvis.core.router import ToolRouter
        self.router = ToolRouter(self.brain, self.registry)

        self.listener = Listener(config, self.bus, self.state, tts=self.tts) \
            if voice else None
        self.ctx.listener = self.listener

        self.conversation = Conversation(max_turns=config.get_typed("llm.max_history_turns", 12))
        self.conversation.set_system(build_system_prompt(self.ctx, tool_names=[]))

        self.proactive = ProactiveEngine(self.ctx)
        self._abort = threading.Event()
        self._text_stop = threading.Event()
        self._turn_lock = threading.Lock()
        self._pending_suggestion = None
        self.ui = None
        self.hud = None

    # ==================================================================
    # lifecycle
    # ==================================================================
    def start(self) -> None:
        if not self.brain.ping():
            raise RuntimeError(
                "Ollama is not reachable at " + self.config.llm.host +
                ". Start it with: ollama serve")
        self._init_skills()
        self._init_ui()
        if self.voice:
            self._init_hotkeys()

        self.tts.start()
        if self.listener:
            self.listener.set_text_callback(lambda t: self.handle_utterance(t, source="voice"))
            self.listener.start()
        self.reminders.start()
        self.proactive.start()

        threading.Thread(target=self._warmup, name="warmup", daemon=True).start()
        log.info("JARVIS is ready. %d skills loaded.", len(self.registry.all()))

    def _init_skills(self) -> None:
        self.reminders.on_due = self._on_reminder_due

    def _init_ui(self) -> None:
        if self.config.get_typed("ui.console", True):
            from jarvis.ui.console import ConsoleUI
            self.ui = ConsoleUI(self.config, self.bus, self.state)
        if self.config.get_typed("ui.hud", True):
            try:
                from jarvis.ui.hud import HUD
                self.hud = HUD(self.config, self.bus, self.state)
                self.hud.start()
            except Exception as exc:
                log.warning("HUD disabled: %s", exc)

    def _init_hotkeys(self) -> None:
        hk = self.config.hotkeys
        try:
            keyboard.add_hotkey(hk.listen, self._hotkey_listen, suppress=False)
            keyboard.add_hotkey(hk.interrupt, self._hotkey_interrupt, suppress=False)
            keyboard.add_hotkey(hk.mute, self._hotkey_mute, suppress=False)
            log.info("hotkeys: listen=%s interrupt=%s mute=%s", hk.listen, hk.interrupt, hk.mute)
        except Exception as exc:
            log.warning("hotkeys unavailable (try running as admin): %s", exc)

    def _warmup(self) -> None:
        try:
            if self.voice:
                from jarvis.audio.stt import get_stt
                stt = get_stt(self.config)
                stt.warmup()
            t0 = time.time()
            log.info("warming up %sembeddings and tool router...",
                     "whisper, chat model, " if self.voice else "chat model, ")
            self.brain.embed_text(["warmup"])
            t_embed = time.time()
            self.brain.chat([{"role": "user", "content": "Reply with the single word OK."}])
            t_chat = time.time()
            self.router.warm()
            t_router = time.time()
            log.info(
                "warmup complete in %.1fs (embeddings %.1fs, chat %.1fs, router %.1fs)",
                t_router - t0, t_embed - t0, t_chat - t_embed, t_router - t_chat)
        except Exception:
            log.exception("warmup failed")

    def shutdown(self) -> None:
        log.info("shutting down")
        text_stop = getattr(self, "_text_stop", None)
        if text_stop is not None:
            text_stop.set()
        # KeyboardInterrupt inherits BaseException, not Exception; a second
        # Ctrl+C during shutdown must not produce a traceback.
        for fn in (
            lambda: self.proactive.stop(),
            lambda: self.reminders.stop(),
            lambda: self.listener.stop() if self.listener else None,
            lambda: self.tts.shutdown(),
            lambda: self.hud.stop() if self.hud else None,
        ):
            try:
                fn()
            except BaseException:
                pass

    # ==================================================================
    # hotkeys
    # ==================================================================
    def _hotkey_listen(self) -> None:
        if not self.listener:
            return
        self.bus.emit("hotkey", name="listen")
        self.listener.begin_capture(source="hotkey")

    def _hotkey_interrupt(self) -> None:
        self.bus.emit("hotkey", name="interrupt")
        self.interrupt()

    def _hotkey_mute(self) -> None:
        if not self.listener:
            return
        self.bus.emit("hotkey", name="mute")
        self.listener.toggle_mute()
        self.tts.speak("Muted." if self.state.get("muted") else "Listening again.")

    def interrupt(self) -> None:
        self._abort.set()
        self.tts.stop()

    # ==================================================================
    # main turn
    # ==================================================================
    def handle_utterance(self, text: str, source: str = "voice") -> None:
        text = self._clean(text)
        if not text:
            return
        self.state.mark_speech()
        self.bus.emit("user:said", text=text, source=source)
        self.memory.remember(f"User said: {text}", category="event")

        # tiny built-in commands that shouldn't burn a model call
        low = text.lower().strip(" .!?")
        if low in ("stop", "be quiet", "silence", "shut up", "quiet"):
            self.interrupt()
            return
        if low in ("never mind", "nevermind", "cancel", "forget it"):
            self.tts.speak("Okay.")
            return
        if low in EXIT_COMMANDS:
            self.shutdown()
            return

        open_match = _OPEN_COMMAND.match(text)
        with self._turn_lock:
            self.state.set("processing", True)
            self._abort.clear()
            try:
                if low in CAPABILITY_QUESTIONS:
                    reply = self._capability_reply()
                elif open_match:
                    reply = self._open_command_reply(open_match.group(1))
                else:
                    reply = self._run_turn(text)
                if reply:
                    self.bus.emit("assistant:said", text=reply)
                    self.memory.remember(f"I said: {reply}", category="event")
                    self._maybe_suggest(reply, text)
            except Exception:
                log.exception("turn failed")
                self.tts.speak("Sorry, something went wrong on my end.")
            finally:
                self.state.set("processing", False)

    def _tool_reply(self, name: str, args: dict, fallback: str) -> str:
        """Execute a tool directly and speak its result without an LLM call."""
        self.bus.emit("tool:call", name=name, args=args)
        content, speech, _meta = asyncio.run(self._exec_tool(name, args))
        self.bus.emit("tool:result", name=name, result=content)
        text = " ".join((speech or content or "").split()) or fallback
        self._speak_sentence(text)
        return text

    def _capability_reply(self) -> str:
        """Answer capability questions via the tool, not model guesswork."""
        return self._tool_reply(
            "list_capabilities", {},
            "I can help with your system, files, web, reminders, and more.")

    def _open_command_reply(self, target: str) -> str:
        """Guarantee 'open X' / 'go to X' works without tool-selection guesses."""
        target = target.strip().strip(" .!?")
        key = target.lower()
        url = WEBSITE_TARGETS.get(key)
        if not url and _DOMAIN.match(key):
            url = key if key.startswith("http") else "https://" + key
        if url:
            return self._tool_reply(
                "open_website", {"url": url}, f"Opening {url}.")
        return self._tool_reply(
            "launch_app", {"app": target}, f"Opening {target}.")

    def _run_turn(self, text: str) -> str:
        self.conversation.add("user", text)

        query_vector = None
        try:
            embedded = self.brain.embed_text([text])
            if embedded and embedded[0]:
                query_vector = embedded[0]
        except Exception:
            log.exception("query embedding failed; falling back to per-call embeddings")

        tools = self.router.schemas(text, query_vector=query_vector)
        self._set_turn_prompt(tools)
        recall = build_memory_context(self.ctx, text, query_vector=query_vector)
        messages = self.conversation.as_messages()
        if recall:
            messages.insert(1, {"role": "system", "content": recall})

        spoken_parts: list[str] = []
        used_tools: set[str] = set()

        for round_no in range(MAX_TOOL_ROUNDS):
            self.bus.emit("assistant:thinking", preview="thinking...")
            spoken = {"buffer": ""}
            message = self.brain.chat(
                messages, tools=tools,
                on_token=lambda tok: self._on_token(tok, spoken),
                signal=lambda: self._abort.is_set() or self.state.get("listening"),
            )
            # flush any unspoken tail of streamed text
            if spoken["buffer"].strip():
                self._speak_sentence(spoken["buffer"].strip())

            if self._abort.is_set():
                log.info("turn aborted")
                return ""

            tool_calls = message.get("tool_calls")
            if not tool_calls:
                content = (message.get("content") or "").strip()
                self.conversation.messages.append({"role": "assistant", "content": content})
                return content

            # register assistant tool-call message then execute tools
            self.conversation.messages.append({
                "role": "assistant",
                "content": message.get("content", ""),
                "tool_calls": tool_calls,
            })
            for call in tool_calls:
                fn = call.get("function", {})
                name = fn.get("name")
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    import json
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                self.bus.emit("tool:call", name=name, args=args)
                content, speech, meta = asyncio.run(self._exec_tool(name, args))
                self.bus.emit("tool:result", name=name, result=content)
                used_tools.add(name)
                self.conversation.add_tool(name, content)
                if meta.get("suggestion"):
                    self._pending_suggestion = meta["suggestion"]

            # rebuild messages for next round, keeping used tools available
            tools = self.router.schemas(
                text, recent=used_tools, query_vector=query_vector)
            self._set_turn_prompt(tools)
            messages = self.conversation.as_messages()
            recall = build_memory_context(self.ctx, text, query_vector=query_vector)
            if recall:
                messages.insert(1, {"role": "system", "content": recall})

        return " ".join(spoken_parts[-2:]) if spoken_parts else "I've done what I can for now."

    def _set_turn_prompt(self, tools: list[dict]) -> None:
        """Keep the system prompt's tool list identical to this turn's schemas."""
        names = [tool["function"]["name"] for tool in tools]
        self.conversation.set_system(build_system_prompt(self.ctx, tool_names=names))

    async def _exec_tool(self, name: str, args: dict):
        tool = self.registry.get(name)
        if not tool:
            return f"Unknown tool {name}", None, {}
        return await tool.execute(**args)

    def _on_token(self, token: str, spoken: dict) -> None:
        spoken["buffer"] += token
        parts = _SENTENCE.split(spoken["buffer"])
        if len(parts) > 1:
            for sentence in parts[:-1]:
                if sentence.strip():
                    self._speak_sentence(sentence.strip())
            spoken["buffer"] = parts[-1]

    def _speak_sentence(self, sentence: str) -> None:
        cleaned = self._spoken_clean(sentence)
        if cleaned:
            self.tts.speak(cleaned, interrupt=False)

    def _maybe_suggest(self, reply: str, user_text: str) -> None:
        sug = getattr(self, "_pending_suggestion", None)
        if sug:
            self._pending_suggestion = None
            self.proactive.suggest(sug)

    def _on_reminder_due(self, item: dict) -> None:
        msg = f"Reminder: {item['text']}."
        self.bus.emit("proactive:speak", text=msg, source="reminder")
        self.memory.remember(f"[reminder fired] {item['text']}", category="event")
        self.tts.speak(msg, interrupt=False)

    # ==================================================================
    # helpers
    # ==================================================================
    def _clean(self, text: str) -> str:
        text = " ".join(text.split())
        wake = self.config.wake.word.lower()
        low = text.lower()
        for candidate in (wake, "hey jarvis", "jarvis"):
            if low.startswith(candidate):
                text = text[len(candidate):].lstrip(" ,.!?")
                break
        return text.strip()

    @staticmethod
    def _spoken_clean(text: str) -> str:
        # strip markdown-ish artifacts so TTS doesn't read symbols
        text = re.sub(r"[*_`#]+", "", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def run_forever(self) -> None:
        """Block on a stop event while a daemon thread reads typed commands."""
        from jarvis.ui.console import TextInput

        stop = self._text_stop
        stop.clear()
        text_input = TextInput(self.ui.console if self.ui else None)
        text_input.start(
            lambda text: self.handle_utterance(text, source="text"), stop)

        try:
            # The main thread owns signal handling, so Ctrl+C lands here rather
            # than in the input worker. Either path just sets ``stop``; run.py's
            # finally block performs the real shutdown.
            while not stop.wait(0.25):
                pass
        except KeyboardInterrupt:
            log.info("interrupt received; shutting down")
        finally:
            stop.set()