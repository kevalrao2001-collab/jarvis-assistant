"""WAV / PCM playback through sounddevice with interruption support."""
from __future__ import annotations

import threading

import numpy as np
import sounddevice as sd

from jarvis.logging_setup import get_logger

log = get_logger("audio.play")

_play_lock = threading.RLock()
_stop_event = threading.Event()


def stop() -> None:
    """Interrupt whatever is currently playing."""
    _stop_event.set()
    try:
        sd.stop()
    except Exception:
        pass


def get_speaker_device() -> int | None:
    """Pick a default output device; None means OS default."""
    try:
        devs = sd.query_devices()
        for idx, d in enumerate(devs):
            if d.get("max_output_channels", 0) > 0 and "Speaker" in str(d.get("name", "")):
                return idx
    except Exception:
        pass
    return None


def play_pcm(samples: np.ndarray, sample_rate: int, wait: bool = True,
             channels: int | None = None) -> None:
    """Play int16 or float PCM data. Respects repeated calls to stop()."""
    if samples is None or len(samples) == 0:
        return
    if samples.dtype == np.float32 or samples.dtype == np.float64:
        samples = np.clip(samples, -1.0, 1.0)
        samples = (samples * 32767).astype(np.int16)
    samples = np.ascontiguousarray(samples, dtype=np.int16)
    if channels and samples.ndim == 1:
        samples = np.repeat(samples[:, None], channels, axis=1)

    with _play_lock:
        _stop_event.clear()
        dev = get_speaker_device()
        try:
            sd.play(samples, sample_rate, device=dev)
            if wait:
                sd.wait()
        except Exception as exc:
            log.warning("playback failed: %s", exc)
            try:
                sd.stop()
            except Exception:
                pass
    _stop_event.clear()


def play_file(path, wait: bool = True) -> None:
    import soundfile as sf
    data, sr = sf.read(path, dtype="int16", always_2d=False)
    play_pcm(data if data.ndim == 2 else data[:, None], sr, wait=wait)