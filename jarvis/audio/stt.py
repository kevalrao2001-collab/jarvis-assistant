"""Speech-to-text via faster-whisper (local, CPU-friendly)."""
from __future__ import annotations

import io
import queue
import tempfile
import threading
import time
import wave

import numpy as np

from jarvis.config import Config
from jarvis.logging_setup import get_logger

log = get_logger("audio.stt")

_INSTANCE = None   # lazy singleton


def get_stt(config: Config):
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = STT(config)
    return _INSTANCE


class STT:
    def __init__(self, config: Config):
        self.config = config
        self._model = None
        self._model_lock = threading.Lock()
        self._loaded_model_name: str | None = None

    # -- warm-up ----------------------------------------------------------
    def warmup(self) -> None:
        """Load the STT model now so the first real transcribe() is fast."""
        self._ensure_model(self.config.stt.model)

    # -- model lifecycle ----------------------------------------------
    def _load_model(self, model_name: str):
        from faster_whisper import WhisperModel
        log.info("loading whisper model %r on %s (%s)...", model_name,
                 self.config.stt.device, self.config.stt.compute_type)
        t0 = time.time()
        model = WhisperModel(
            model_name,
            device=self.config.stt.device,
            compute_type=self.config.stt.compute_type,
        )
        log.info("whisper %s ready in %.1fs", model_name, time.time() - t0)
        self._loaded_model_name = model_name
        return model

    def _ensure_model(self, model_name: str):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    self._model = self._load_model(model_name)
        return self._model

    def reload(self, model_name: str):
        """Swap the running model (useful to switch tiny<->medium at runtime)."""
        with self._model_lock:
            self._model = self._load_model(model_name)

    # -- transcription -------------------------------------------------
    def transcribe(self, pcm: np.ndarray, sample_rate: int, model_name: str | None = None) -> str:
        """Transcribe a mono int16 numpy array -> text.

        English is forced so faster-whisper does not auto-detect and
        hallucinate a random language (e.g. Arabic) on short utterances.
        """
        model_name = model_name or self.config.stt.model
        model = self._ensure_model(model_name)
        pcm = np.ascontiguousarray(pcm, dtype=np.float32) / 32768.0
        language = self.config.stt.language or "en"
        segments, info = model.transcribe(
            pcm,
            beam_size=5,
            language=language,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=400),
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        return text


class StreamingTranscriber:
    """Transcribe raw interleaved mic chunks; useful for keyword spotting.

    Keeps the audio 16k mono by design (VAD/mic pipeline already converts).
    """

    def __init__(self, config: Config, sample_rate: int = 16000):
        self.config = config
        self.sample_rate = sample_rate
        self._buf = np.zeros(0, dtype=np.int16)

    def feed(self, chunk: np.ndarray) -> np.ndarray:
        self._buf = np.concatenate([self._buf, chunk])
        keep = int(self.sample_rate * 3.0)   # keep last 3s for wake spotting
        if len(self._buf) > keep:
            self._buf = self._buf[-keep:]
        return self._buf

    def reset(self):
        self._buf = np.zeros(0, dtype=np.int16)