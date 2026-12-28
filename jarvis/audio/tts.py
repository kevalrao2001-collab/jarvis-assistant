"""Layered text-to-speech engine.

Priority chain (per config):
  1. edge  -> Microsoft Edge neural voices (cloud, very natural)
  2. piper -> local neural model (.onnx)
  3. sapi  -> Windows built-in SAPI voice (always works offline)

Runs on a background worker thread feeding a queue so that speech can be
queued while Jarvis continues thinking.  ``stop()`` interrupts instantly.
"""
from __future__ import annotations

import asyncio
import io
import os
import queue
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from jarvis.audio import play as player
from jarvis.config import Config
from jarvis.core.bus import EventBus
from jarvis.core.state import State
from jarvis.logging_setup import get_logger

log = get_logger("audio.tts")

PIPER_VOICES_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


def _piper_url(model_path: Path, suffix: str) -> str:
    """Map en_US-lessac-high.onnx -> en/en_US/lessac/high/<name>."""
    stem = model_path.name[:-5] if model_path.name.endswith(".onnx") else model_path.stem
    parts = stem.split("-")
    if len(parts) >= 3:
        lang, voice, quality = parts[:3]
        return f"{PIPER_VOICES_URL}/{lang[:2]}/{lang}/{voice}/{quality}/{stem}{suffix}"
    return f"{PIPER_VOICES_URL}/{stem}{suffix}"


def ensure_piper_voice(config: Config) -> bool:
    """Download the configured Piper voice (and its config) if missing."""
    raw = config.resolve("tts.piper_voice", "") or ""
    if not raw:
        return False
    model = Path(os.path.expandvars(os.path.expanduser(raw)))
    meta = Path(str(model) + ".json")
    if model.exists() and meta.exists():
        return True
    model.parent.mkdir(parents=True, exist_ok=True)
    for url, dest in ((_piper_url(model, ".onnx"), model),
                      (_piper_url(model, ".onnx.json"), meta)):
        if dest.exists():
            continue
        tmp = dest.with_name(dest.name + ".part")
        try:
            log.info("downloading piper voice %s (this happens once)...", dest.name)
            req = urllib.request.Request(url, headers={"User-Agent": "JARVIS/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    if total and done % (20 << 20) < (1 << 20):
                        log.info("  %s: %.0f / %.0f MB", dest.name,
                                 done / 1e6, total / 1e6)
            tmp.replace(dest)
        except Exception as exc:
            log.warning("could not download %s: %s", dest.name, exc)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return False
    return model.exists() and meta.exists()


class TTS:
    def __init__(self, config: Config, bus: EventBus, state: State,
                 enabled: bool = True):
        self.config = config
        self.bus = bus
        self.state = state
        self.enabled = enabled
        self.queue: "queue.Queue[str | None]" = queue.Queue()
        self._thread: threading.Thread | None = None
        self._engine_cache = {}
        self._dead_engines: set[str] = set()
        self._stop_requested = threading.Event()
        self._backend = None  # lazily resolved

    # ------------------------------------------------------------------
    def start(self) -> None:
        if not self.enabled:
            return
        if self._thread and self._thread.is_alive():
            return
        ensure_piper_voice(self.config)
        self._stop_requested.clear()
        self._thread = threading.Thread(target=self._worker, name="tts-worker", daemon=True)
        self._thread.start()
        log.info("TTS worker started")

    def stop(self) -> None:
        """Interrupt the current utterance without killing the worker."""
        self.clear_queue()
        player.stop()

    def shutdown(self) -> None:
        """Stop playback and terminate the worker thread."""
        self._stop_requested.set()
        self.clear_queue()
        player.stop()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=3)

    def clear_queue(self) -> None:
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break

    def speak(self, text: str, interrupt: bool = True) -> None:
        """Queue text to be spoken. If interrupt, drop pending utterances."""
        if not self.enabled:
            return
        text = " ".join((text or "").split())
        if not text:
            return
        if interrupt:
            self.clear_queue()
        self.queue.put(text)

    def wait_until_done(self, timeout: float = 60) -> bool:
        """Block until the queue drains / speech completes."""
        if not self.enabled:
            return True
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.queue.empty() and not self.state.get("speaking"):
                return True
            time.sleep(0.1)
        return False

    # ------------------------------------------------------------------
    def _worker(self) -> None:
        while not self._stop_requested.is_set():
            try:
                text = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._speak_blocking(text)
            except Exception:
                log.exception("TTS failed for %r", text[:80])
            finally:
                self.queue.task_done()
                self.state.set("speaking", False)
                self.bus.emit("tts:done", text=text)
        log.info("TTS worker stopped")

    def _speak_blocking(self, text: str) -> None:
        self.state.set("speaking", True)
        self.bus.emit("tts:start", text=text)
        tried: set[str] = set()
        while True:
            engine = self._next_engine(exclude=tried)
            if not engine:
                break
            try:
                if engine == "edge":
                    played = self._play_edge(text)
                elif engine == "piper":
                    played = self._play_piper(text)
                elif engine == "sapi":
                    played = self._play_sapi(text)
                else:
                    played = False
            except Exception as exc:
                log.warning("engine %s failed: %s", engine, exc)
                played = False
            if played:
                return
            log.warning("engine %s produced no audio; disabling for this session", engine)
            self._dead_engines.add(engine)
            self._engine_cache.pop(engine, None)
            if self._backend == engine:
                self._backend = None
            tried.add(engine)
        log.error("all TTS engines failed for %r", text[:80])

    def _next_engine(self, exclude: set[str] | None = None) -> str | None:
        exclude = exclude or set()
        if self._backend and self._backend not in exclude \
                and self._backend not in self._dead_engines:
            return self._backend
        for name in self.config.tts.engines:
            if name in exclude or name in self._dead_engines:
                continue
            if name in self._engine_cache and self._engine_cache[name]:
                self._backend = name
                return name
            if name == "edge" and self._test_net():
                self._engine_cache[name] = True
                self._backend = name
                return name
            if name == "piper":
                voice = self.config.resolve("tts.piper_voice")
                if voice and worker._piper_load(voice) is not None:  # type: ignore[attr-defined]
                    self._engine_cache[name] = True
                    self._backend = name
                    return name
            if name == "sapi":
                self._engine_cache[name] = True
                self._backend = name
                return name
        return None

    # -- engines -------------------------------------------------------
    def _play_edge(self, text: str) -> bool:
        import edge_tts
        import miniaudio

        voice = self.config.tts.edge_voice
        rate = int(self.config.get_typed("tts.edge_rate_pct", -4))

        async def gen():
            buf = bytearray()
            comm = edge_tts.Communicate(text, voice, rate=str(rate) + "%")
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    buf.extend(chunk["data"])
            return bytes(buf)

        try:
            mp3 = asyncio.run(gen())
        except RuntimeError as exc:  # nested loop in a thread
            loop = asyncio.new_event_loop()
            try:
                mp3 = loop.run_until_complete(gen())
            finally:
                loop.close()
        if not mp3:
            return False
        dec = miniaudio.decode(mp3, output_format=miniaudio.SampleFormat.SIGNED16)
        pcm = np.frombuffer(dec.samples, dtype=np.int16).reshape(-1, dec.nchannels)
        pcm = pcm[:, :1] if dec.nchannels > 1 else pcm  # left channel mono
        player.play_pcm(pcm[:, None] if pcm.ndim == 1 else pcm, dec.sample_rate)
        return True

    def _play_piper(self, text: str) -> bool:
        from piper import PiperVoice

        voice = self.config.resolve("tts.piper_voice")
        model = worker._piper_load(voice)  # type: ignore[attr-defined]
        if model is None:
            return False
        parts = [c.audio_float_array for c in model.synthesize(text)]
        if not parts:
            return False
        data = np.concatenate(parts)
        player.play_pcm(data, model.config.sample_rate)
        return True

    def _play_sapi(self, text: str) -> bool:
        import tempfile
        import wave

        import pyttsx3

        eng = pyttsx3.init()
        rate = max(100, min(300, eng.getProperty("rate") - 20))
        eng.setProperty("rate", rate)
        volume = self.config.get_typed("tts.volume", 1.0)
        eng.setProperty("volume", max(0.0, min(1.0, volume)))

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        eng.save_to_file(text, tmp.name)
        eng.runAndWait()
        eng.stop()

        with wave.open(tmp.name, "rb") as wf:
            sr = wf.getframerate()
            n = wf.getnframes()
            pcm = np.frombuffer(wf.readframes(n), dtype=np.int16).reshape(-1, wf.getnchannels())
        player.play_pcm(pcm[:, :1] if pcm.ndim == 2 and pcm.shape[1] > 1 else pcm, sr)
        try:
            __import__("os").remove(tmp.name)
        except OSError:
            pass
        return True

    @staticmethod
    def _test_net(timeout: float = 2.0) -> bool:
        try:
            import urllib.request
            urllib.request.urlopen("https://www.bing.com", timeout=timeout)
            return True
        except Exception:
            return False


class _PiperCache:
    """Lazy singleton piper voice loader."""

    def __init__(self):
        self._voice = None
        self._path = None

    def _piper_load(self, path: str):
        from piper import PiperVoice
        if self._path == path and self._voice is not None:
            return self._voice
        if not path:
            return None
        try:
            self._voice = PiperVoice.load(path)
            self._path = path
            return self._voice
        except Exception:
            return None


worker = _PiperCache()