"""Audio input: always-on wake word, speech recording, helpers.

All processing is local. The microphone stream is 16 kHz mono, which is
what both openWakeWord and faster-whisper expect.
"""

from __future__ import annotations

import time
from typing import Callable, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .config import Config


def list_devices() -> None:
    """Print available audio devices (run scripts/test_mic.py)."""
    import sounddevice as sd

    print(sd.query_devices())


class Recorder:
    """Record microphone audio as float32 in [-1, 1]."""

    def __init__(self, cfg: "Config") -> None:
        self.sample_rate = int(cfg.get("audio.sample_rate", 16000))
        self.device = cfg.get("audio.device_index", None)
        self.silence_threshold = float(cfg.get("audio.silence_threshold", 0.012))
        self.silence_duration = float(cfg.get("audio.silence_duration", 0.9))
        self.max_seconds = float(cfg.get("audio.max_record_seconds", 12))

    def _stream_kwargs(self) -> dict:
        kwargs: dict = {"samplerate": self.sample_rate, "channels": 1}
        if self.device is not None:
            kwargs["device"] = int(self.device)
        return kwargs

    def record(self, seconds: float) -> np.ndarray:
        """Fixed-length recording."""
        import sounddevice as sd

        frames = int(seconds * self.sample_rate)
        audio = sd.rec(
            frames, dtype="float32", **self._stream_kwargs()
        )
        sd.wait()
        return np.asarray(audio, dtype=np.float32).reshape(-1)

    def record_until_silence(self, max_seconds: float | None = None) -> np.ndarray:
        """Record until the user stops talking (or timeout)."""
        import sounddevice as sd

        limit = float(max_seconds or self.max_seconds)
        block = int(0.10 * self.sample_rate)  # 100 ms blocks
        collected: list[np.ndarray] = []
        silent_for = 0.0
        speaking_time = 0.0
        finished = {"value": False}

        def callback(indata, frame_count, time_info, status):  # noqa: ANN001
            nonlocal silent_for, speaking_time
            chunk = np.asarray(indata, dtype=np.float32).reshape(-1)
            collected.append(chunk.copy())
            rms = float(np.sqrt(np.mean(chunk**2))) if chunk.size else 0.0
            if rms >= self.silence_threshold:
                silent_for = 0.0
                speaking_time += frame_count / self.sample_rate
            else:
                silent_for += frame_count / self.sample_rate
            if speaking_time >= 0.3 and silent_for >= self.silence_duration:
                finished["value"] = True

        with sd.InputStream(
            dtype="float32", blocksize=block, callback=callback,
            **self._stream_kwargs()
        ):
            start = time.monotonic()
            while not finished["value"] and (time.monotonic() - start) < limit:
                time.sleep(0.05)

        if not collected:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(collected).astype(np.float32)


class WakeWordListener:
    """Always-on listener using openWakeWord ONNX models."""

    CHUNK = 1280  # 80 ms at 16 kHz — required by openWakeWord

    def __init__(self, cfg: "Config") -> None:
        self.sample_rate = int(cfg.get("audio.sample_rate", 16000))
        self.device = cfg.get("audio.device_index", None)
        self.models: list[str] = list(cfg.get("audio.wake_models", ["hey_jarvis"]))
        self.threshold = float(cfg.get("audio.wake_threshold", 0.5))
        self.cooldown = float(cfg.get("audio.wake_cooldown_seconds", 3))
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from openWakeWord import Model

        self._model = Model(
            wakeword_models=self.models,
            inference_framework="onnxruntime",
        )

    def listen(
        self,
        timeout: float | None = None,
        on_detect: Callable[[str], None] | None = None,
    ) -> str | None:
        """Block until a wake word is detected; return its model name."""
        import sounddevice as sd

        self._load()
        kwargs: dict = {
            "samplerate": self.sample_rate,
            "channels": 1,
            "dtype": "int16",
            "blocksize": self.CHUNK,
        }
        if self.device is not None:
            kwargs["device"] = int(self.device)

        last_fired = 0.0
        start = time.monotonic()
        with sd.InputStream(**kwargs) as stream:
            while True:
                if timeout is not None and (time.monotonic() - start) >= timeout:
                    return None
                chunk, _ = stream.read(self.CHUNK)
                predictions = self._model.predict(np.asarray(chunk).reshape(-1))
                now = time.monotonic()
                for name, scores in predictions.items():
                    score = float(np.max(np.asarray(scores)))
                    if score >= self.threshold and (now - last_fired) >= self.cooldown:
                        last_fired = now
                        if on_detect:
                            on_detect(name)
                        return name


class BargeInMonitor:
    """Watch the mic while Li Ei is talking; call on_speech() if the user talks over her.

    This enables natural friend-like interruptions. It assumes the micro-
    phone does not strongly pick up the speakers (use headphones if needed).
    """

    def __init__(
        self,
        cfg: "Config",
        on_speech: Callable[[], None],
        threshold: float | None = None,
    ) -> None:
        self.sample_rate = int(cfg.get("audio.sample_rate", 16000))
        self.device = cfg.get("audio.device_index", None)
        self.threshold = float(
            threshold if threshold is not None
            else cfg.get("conversation.barge_in_threshold", 0.02)
        )
        self.on_speech = on_speech
        self._stream = None
        self._speech_time = 0.0
        self._fired = False

    def reset(self) -> None:
        self._speech_time = 0.0
        self._fired = False

    def _callback(self, indata, frame_count, time_info, status):  # noqa: ANN001
        if self._fired:
            return
        chunk = np.asarray(indata, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(chunk**2))) if chunk.size else 0.0
        if rms >= self.threshold:
            self._speech_time += frame_count / self.sample_rate
            if self._speech_time >= 0.3:
                self._fired = True
                self.on_speech()
        else:
            self._speech_time = 0.0

    def start(self) -> None:
        import sounddevice as sd

        if self._stream is not None:
            return
        kwargs: dict = {
            "samplerate": self.sample_rate,
            "channels": 1,
            "dtype": "float32",
            "blocksize": 640,
            "callback": self._callback,
        }
        if self.device is not None:
            kwargs["device"] = int(self.device)
        self.reset()
        self._stream = sd.InputStream(**kwargs)
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
