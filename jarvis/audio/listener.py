"""Always-on microphone listener.

Pipeline (all mono int16 @16000Hz):

    mic -> InputStream -> queue of 32ms blocks
                         -> [wake mode] WakeWord spotting
                         -> VAD gating for utterance capture
                         -> on <utterance end> -> STT -> callback

Modes (via config + runtime toggles):
    wake        : listen continuously, capture only after wake word
    push-to-talk: capture only while hotkey held / toggled
    always      : capture whenever voice detected (hands-free)
"""
from __future__ import annotations

import queue
import threading
import time

import numpy as np
import sounddevice as sd

from jarvis.audio import play as player
from jarvis.audio.stt import get_stt
from jarvis.audio.vad import EnergyVAD
from jarvis.audio.wake import WakeWord
from jarvis.config import Config
from jarvis.core.bus import EventBus
from jarvis.core.state import State
from jarvis.logging_setup import get_logger

log = get_logger("audio.listener")

BLOCK = 512  # ~32ms @16k


class Listener:
    def __init__(self, config: Config, bus: EventBus, state: State, tts=None):
        self.config = config
        self.bus = bus
        self.state = state
        self.tts = tts
        self.sample_rate = config.get_typed("audio.sample_rate", 16000)
        self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=512)
        self._stream = None
        self._enabled = True
        self._capture_armed = False       # currently freezing utterance
        self._ptt_active = False
        self._when_ptt = False
        self._force_capture = False
        self._utterance = np.zeros(0, dtype=np.int16)
        self._silence = 0.0
        self._recorded_speech = 0.0
        self._last_wake = 0.0

        self.vad = EnergyVAD(threshold=config.get_typed("audio.vad_threshold", 0.03))
        wake_cfg = config.wake
        self.wake = WakeWord(
            word=wake_cfg.word,
            sensitivity=wake_cfg.sensitivity,
            cooldown_seconds=wake_cfg.cooldown_seconds,
        ) if wake_cfg.enabled and config.get_typed("wake.enabled", True) else None

        self.silence_seconds = config.get_typed("audio.silence_seconds", 1.0)
        # Absolute floor for "silence"; the effective gate is lifted to the
        # midpoint between the quietest and loudest levels heard this turn so
        # a noisy room can't keep the mic open indefinitely.
        self.silence_rms = config.get_typed("audio.silence_rms", 0.02)
        self.max_seconds = config.get_typed("audio.max_utterance_seconds", 10)
        self._peak_rms = 0.0
        self._min_rms = float("inf")

        self._thread = threading.Thread(target=self._run, name="listener", daemon=True)
        self._on_text = None

    # ------------------------------------------------------------------
    def set_text_callback(self, cb) -> None:
        self._on_text = cb

    def start(self) -> None:
        self._open_stream()
        self._thread.start()
        log.info("listener started (wake=%s)", bool(self.wake))

    def stop(self) -> None:
        self._enabled = False
        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
        t = getattr(self, "_thread", None)
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=3)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        self.state.set("muted", not enabled)
        self.bus.emit("listener:state", enabled=enabled)
        if not enabled:
            self._capture_armed = False
            self._utterance = np.zeros(0, dtype=np.int16)
            self._peak_rms = 0.0
            self._min_rms = float("inf")

    def toggle_mute(self):
        self.set_enabled(not self._enabled)

    def set_push_to_talk(self, active: bool) -> None:
        """PTT is a toggle: active=True starts capturing until silence."""
        if active:
            self._force_capture = True
            if not self._capture_armed:
                self.begin_capture()
        else:
            self._force_capture = False

    def finish_ptt(self):
        """Called when PTT key released -> finalize current utterance."""
        if self._capture_armed and len(self._utterance) > 0:
            self._finalize()
        self._ptt_active = False

    def begin_capture(self, source: str = "manual") -> None:
        self._capture_armed = True
        self.vad.reset()
        self._utterance = np.zeros(0, dtype=np.int16)
        self._silence = 0.0
        self._recorded_speech = 0.0
        self._peak_rms = 0.0
        self._min_rms = float("inf")
        self.state.set("listening", True)
        self.bus.emit("listener:capture", source=source)
        log.info("recording (source=%s, silence=%.1fs)", source, self.silence_seconds)

    def interrupt_speech(self) -> None:
        """Stops Jarvis talking and starts capturing (barge-in)."""
        if self.tts:
            self.tts.stop()
        self.begin_capture(source="barge")
        # Flash a beep so user knows we heard them
        try:
            self._beep()
        except Exception:
            pass

    @staticmethod
    def _beep() -> None:
        t = np.linspace(0, 0.06, int(0.06 * 16000), endpoint=False)
        tone = 0.2 * np.sin(2 * np.pi * 880 * t).astype(np.float32)
        player.play_pcm(tone, 16000, wait=False)

    # ------------------------------------------------------------------
    def _open_stream(self) -> None:
        device = int(self.config.get_typed("audio.input_device", -1))
        try:
            self._stream = sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=BLOCK,
                device=None if device < 0 else device,
                channels=1,
                dtype="int16",
                callback=self._raw_cb,
            )
            self._stream.start()
        except Exception as exc:
            log.error("mic open failed: %s", exc)
            raise

    def _raw_cb(self, indata, frames, timing, status):
        if status:
            log.debug("input status: %s", status)
        self._q.put(np.frombuffer(indata, dtype=np.int16).copy())

    # -- processing loop -------------------------------------------------
    def _run(self) -> None:
        while self._enabled:
            try:
                block = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if self.state.get("muted"):
                continue
            self._process_block(block)
        log.info("listener stopped")

    def _process_block(self, block: np.ndarray) -> None:
        # normalized version for wake word / beep decisions
        norm = block.astype(np.float32) / 32768.0

        # 1) wake-word spotting when not already capturing
        if self.wake and not self._capture_armed and not self._force_capture:
            if self.wake.feed(norm):
                if not self.wake.in_cooldown() and time.time() - self._last_wake > 2:
                    self._last_wake = time.time()
                    self.bus.emit("wake:detected", word=self.wake.phrase)
                    self.begin_capture(source="wake")

        # 2) barge-in: user speaks while Jarvis is talking -> interrupt
        if self.tts and self.config.get_typed("tts.interrupt_on_speech", True):
            speaking = self.state.get("speaking")
            if speaking and not self._capture_armed:
                if self.vad.is_speech(norm):
                    self.interrupt_speech()

        # 3) capture handling
        if self._capture_armed:
            self._record(block, norm)

    def _record(self, block: np.ndarray, norm: np.ndarray) -> None:
        # Use raw RMS, not the heavily smoothed VAD decision used for barge-in.
        # The gate adapts to the room: a constant hum is *silence* once real
        # speech has raised the observed peak.
        level = float(self.vad.rms(norm))
        self._peak_rms = max(self._peak_rms, level)
        self._min_rms = min(self._min_rms, level)
        gate = max(self.silence_rms, (self._peak_rms + self._min_rms) / 2)
        speech = level >= gate
        if speech:
            self._silence = 0.0
            self._recorded_speech += len(block) / self.sample_rate
        else:
            self._silence += len(block) / self.sample_rate

        self._utterance = np.concatenate([self._utterance, block])

        # Enforce max length
        if len(self._utterance) / self.sample_rate > self.max_seconds:
            log.info("capture hit %.1fs limit (silence=%.2fs gate=%.3f)",
                     self.max_seconds, self._silence, gate)
            self._finalize(long=True)
            return

        # End conditions:
        #  - heard at least a bit of speech AND silence long enough
        ended = self._recorded_speech > 0.25 and self._silence >= self.silence_seconds
        if ended:
            log.info("silence cutoff after %.2fs (gate=%.3f peak=%.3f)",
                     self._silence, gate, self._peak_rms)
            self._finalize()
            return

        # PTT manual: got audio even without VAD "speech" (key still down)
        if self._force_capture and self._ptt_active and len(self._utterance) / self.sample_rate > 0.2:
            # keep going; user releases key to stop
            pass

    def _finalize(self, long: bool = False) -> None:
        if len(self._utterance) < int(self.sample_rate * 0.2):
            self._capture_armed = False
            self.state.set("listening", False)
            self._utterance = np.zeros(0, dtype=np.int16)
            self.bus.emit("listener:cancel")
            return
        audio = self._utterance.copy()
        self._capture_armed = False
        self._utterance = np.zeros(0, dtype=np.int16)
        self._silence = 0.0
        self._recorded_speech = 0.0
        self._peak_rms = 0.0
        self._min_rms = float("inf")
        self.state.set("listening", False)
        self.bus.emit("listener:utterance", seconds=len(audio) / self.sample_rate, truncated=long)
        if self._on_text:
            threading.Thread(target=self._transcribe_worker, args=(audio,), daemon=True).start()

    def _transcribe_worker(self, audio: np.ndarray) -> None:
        try:
            t0 = time.time()
            text = get_stt(self.config).transcribe(audio, self.sample_rate)
            log.info("heard (%.1fs, %.1fs stt): %r", len(audio) / self.sample_rate, time.time() - t0, text)
            if text:
                if self._on_text:
                    self._on_text(text)
            else:
                self.bus.emit("stt:empty")
        except Exception:
            self.bus.emit("stt:error")
            log.exception("transcription failed")