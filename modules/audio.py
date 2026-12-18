"""Audio input: one shared microphone stream, wake word, speech recording.

Design (why this file looks the way it does)
--------------------------------------------
The original code opened a *new* sounddevice stream for the wake word, again
for every recording, and again for barge-in.  Every open/close loses ~100-300 ms
of audio (the first words after "Hey ...") and fails if the device is busy.

Now ONE persistent ``MicStream`` owns the hardware and fans 80 ms blocks out
to subscribers (wake word + recorder share ``mic.main``; barge-in gets its own).
A supervisor thread re-opens the device if it is unplugged or stalls.

All processing is local.  Audio is 16 kHz mono int16, which is what both
openWakeWord and faster-whisper expect.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from typing import Any, Callable, TYPE_CHECKING

import numpy as np
from pathlib import Path

if TYPE_CHECKING:
    from .config import Config

log = logging.getLogger("li_ei_home.audio")

BLOCK = 1280  # 80 ms at 16 kHz - the block size openWakeWord requires


class AudioError(RuntimeError):
    """Microphone problems (device missing, stream stalled)."""


class WakeWordUnavailable(RuntimeError):
    """The wake-word engine or its model files could not be loaded."""


def list_devices() -> None:
    """Print available audio devices (run scripts/test_mic.py)."""
    import sounddevice as sd

    print(sd.query_devices())


def rms_int16(chunk: np.ndarray) -> float:
    """Root-mean-square level of an int16 block, scaled to 0..1."""
    if chunk.size == 0:
        return 0.0
    x = chunk.astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(x * x)))


# --------------------------------------------------------------------------
# Shared microphone
# --------------------------------------------------------------------------


class MicSubscription:
    """A bounded queue of mic blocks. When full, the oldest block is dropped."""

    def __init__(self, owner: "MicStream", maxsize: int) -> None:
        self._owner = owner
        self._q: queue.Queue[np.ndarray] = queue.Queue(maxsize=maxsize)

    def put(self, chunk: np.ndarray) -> None:
        try:
            self._q.put_nowait(chunk)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(chunk)
            except queue.Full:
                pass

    def get(self, timeout: float | None = None) -> np.ndarray | None:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def flush(self, keep_last: int = 0) -> int:
        """Drop everything queued (e.g. the echo of our own TTS).

        keep_last keeps the newest N blocks, so after a barge-in the first
        words the user just said are not thrown away with the old echo."""
        drained: list[np.ndarray] = []
        while True:
            try:
                drained.append(self._q.get_nowait())
            except queue.Empty:
                break
        keep = drained[-keep_last:] if keep_last > 0 else []
        for chunk in keep:
            self.put(chunk)
        return len(drained) - len(keep)

    def close(self) -> None:
        self._owner.unsubscribe(self)


class MicStream:
    """Owns the microphone. Re-opens it automatically if it stalls or vanishes."""

    def __init__(
        self,
        cfg: "Config",
        stream_factory: Callable[[Callable[..., None]], Any] | None = None,
    ) -> None:
        self.sample_rate = int(cfg.get("audio.sample_rate", 16000))
        self.device = cfg.get("audio.device_index", None)
        self.stall_seconds = float(cfg.get("audio.stall_seconds", 5))
        self._factory = stream_factory or self._default_factory
        self._subs: list[MicSubscription] = []
        self._lock = threading.Lock()
        self._stream: Any = None
        self._running = False
        self._supervisor: threading.Thread | None = None
        self._last_block = time.monotonic()
        self.restarts = 0
        self.last_error = ""
        self.main = self.subscribe(maxsize=150)  # ~12 s of audio

    # ---------- subscriptions ----------

    def subscribe(self, maxsize: int = 50) -> MicSubscription:
        sub = MicSubscription(self, maxsize)
        with self._lock:
            self._subs.append(sub)
        return sub

    def unsubscribe(self, sub: MicSubscription) -> None:
        with self._lock:
            if sub in self._subs:
                self._subs.remove(sub)

    def feed(self, chunk: np.ndarray) -> None:
        """Push one block to every subscriber (also used by tests)."""
        self._last_block = time.monotonic()
        with self._lock:
            subs = list(self._subs)
        for sub in subs:
            sub.put(chunk)

    # ---------- hardware ----------

    def _default_factory(self, callback: Callable[..., None]) -> Any:
        import sounddevice as sd

        kwargs: dict[str, Any] = {
            "samplerate": self.sample_rate,
            "channels": 1,
            "dtype": "int16",
            "blocksize": BLOCK,
            "callback": callback,
        }
        if self.device is not None:
            kwargs["device"] = int(self.device)
        return sd.InputStream(**kwargs)

    def _callback(self, indata, frame_count, time_info, status) -> None:  # noqa: ANN001
        # Runs on PortAudio's thread: keep it tiny, never log or block here.
        self.feed(np.array(indata, dtype=np.int16, copy=True).reshape(-1))

    def _open(self) -> None:
        stream = self._factory(self._callback)
        stream.start()
        self._stream = stream
        self._last_block = time.monotonic()

    def _close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception as exc:  # noqa: BLE001 - device may already be gone
                log.debug("Mic close error (ignored): %s", exc)

    def start(self) -> "MicStream":
        if self._running:
            return self
        try:
            self._open()
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            raise AudioError(f"Could not open the microphone: {exc}") from exc
        self._running = True
        self._supervisor = threading.Thread(
            target=self._supervise, name="mic-supervisor", daemon=True
        )
        self._supervisor.start()
        return self

    def stop(self) -> None:
        self._running = False
        self._close()

    @property
    def healthy(self) -> bool:
        return self._stream is not None and (
            time.monotonic() - self._last_block
        ) < self.stall_seconds

    def _supervise(self) -> None:
        backoff = 1.0
        while self._running:
            time.sleep(0.5)
            if not self._running:
                return
            if self.healthy:
                backoff = 1.0
                continue
            log.warning("Microphone stalled or missing - reopening")
            self._close()
            try:
                self._open()
                self.restarts += 1
                self.last_error = ""
                backoff = 1.0
                log.info("Microphone reopened (restart #%d)", self.restarts)
            except Exception as exc:  # noqa: BLE001
                self.last_error = str(exc)
                log.error("Microphone reopen failed: %s", exc)
                time.sleep(backoff)
                backoff = min(30.0, backoff * 2)


# --------------------------------------------------------------------------
# Speech detection
# --------------------------------------------------------------------------


class SpeechDetector:
    """Decide whether an 80 ms block contains speech.

    Uses WebRTC VAD when the optional ``webrtcvad`` package is installed
    (much better than a fixed volume threshold) and always combines it with an
    adaptive noise floor, so a noisy fan or AC does not read as speech and a
    quiet room does not need a hand-tuned threshold.
    """

    def __init__(
        self,
        min_threshold: float = 0.012,
        ratio: float = 3.0,
        sample_rate: int = 16000,
        use_webrtc: bool = True,
        aggressiveness: int = 2,
    ) -> None:
        self.min_threshold = float(min_threshold)
        self.ratio = float(ratio)
        self.sample_rate = sample_rate
        self.noise_floor = min_threshold / ratio / 2
        self._max_floor = min_threshold * 2
        self._vad = None
        if use_webrtc:
            try:
                import webrtcvad  # type: ignore

                self._vad = webrtcvad.Vad(int(aggressiveness))
            except Exception:  # noqa: BLE001 - optional dependency
                self._vad = None

    @property
    def threshold(self) -> float:
        return max(self.min_threshold, self.noise_floor * self.ratio)

    def is_speech(self, chunk: np.ndarray) -> bool:
        level = rms_int16(chunk)
        if self._vad is not None:
            frame = int(self.sample_rate * 0.02)  # 20 ms frames
            votes = total = 0
            broken = False
            for i in range(0, len(chunk) - frame + 1, frame):
                total += 1
                try:
                    if self._vad.is_speech(chunk[i : i + frame].tobytes(), self.sample_rate):
                        votes += 1
                except Exception:  # noqa: BLE001
                    broken = True
                    break
            if broken:  # VAD choked on an odd block size: fall back to energy
                speech = level >= self.threshold
            else:
                speech = votes >= max(1, total // 2) and level >= self.min_threshold * 0.6
        else:
            speech = level >= self.threshold
        if not speech:
            self.noise_floor = min(self._max_floor, 0.95 * self.noise_floor + 0.05 * level)
        return speech


def make_detector(cfg: "Config") -> SpeechDetector:
    return SpeechDetector(
        min_threshold=float(cfg.get("audio.silence_threshold", 0.012)),
        sample_rate=int(cfg.get("audio.sample_rate", 16000)),
        use_webrtc=str(cfg.get("audio.vad", "auto")).lower() != "energy",
        aggressiveness=int(cfg.get("audio.vad_aggressiveness", 2)),
    )


# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------


class Recorder:
    """Record one spoken utterance as float32 in [-1, 1]."""

    def __init__(self, cfg: "Config", mic: MicStream | None = None) -> None:
        self.cfg = cfg
        self.sample_rate = int(cfg.get("audio.sample_rate", 16000))
        self.silence_duration = float(cfg.get("audio.silence_duration", 0.9))
        self.max_seconds = float(cfg.get("audio.max_record_seconds", 12))
        self.min_speech = float(cfg.get("audio.min_speech_seconds", 0.25))
        self.onset_blocks = int(cfg.get("audio.onset_blocks", 2))
        self.preroll_blocks = int(cfg.get("audio.preroll_blocks", 4))
        self._mic = mic
        self._own_mic = False
        self.detector = make_detector(cfg)

    @property
    def mic(self) -> MicStream:
        if self._mic is None:  # standalone use (test scripts)
            self._mic = MicStream(self.cfg).start()
            self._own_mic = True
        return self._mic

    def close(self) -> None:
        if self._own_mic and self._mic is not None:
            self._mic.stop()

    def record_until_silence(
        self,
        max_seconds: float | None = None,
        wait_for_speech: float | None = None,
        flush: bool = True,
        abort: Callable[[], bool] | None = None,
    ) -> np.ndarray:
        """Wait for speech, record until the speaker pauses.

        max_seconds     longest utterance, counted from when speech starts
        wait_for_speech how long to wait for anyone to start talking; if nobody
                        does an EMPTY array is returned (caller decides what
                        that means, e.g. idle timeout -> back to wake word)
        flush           discard audio queued before this call (our own TTS echo)
        abort           polled while waiting; if it returns True we give up at once
                        (used for Ctrl-C / service stop)
        """
        limit = float(max_seconds or self.max_seconds)
        wait = float(wait_for_speech if wait_for_speech is not None else limit)
        sub = self.mic.main
        if flush:
            sub.flush()

        preroll: deque[np.ndarray] = deque(maxlen=self.preroll_blocks)
        chunks: list[np.ndarray] = []
        started = False
        onset = 0
        speech_s = silent_s = 0.0
        t0 = time.monotonic()
        t_started = t0
        last_audio = t0

        while True:
            now = time.monotonic()
            if abort is not None and abort():
                return np.zeros(0, dtype=np.float32)
            if not started and now - t0 >= wait:
                return np.zeros(0, dtype=np.float32)
            if started and now - t_started >= limit:
                break
            chunk = sub.get(timeout=0.2)
            if chunk is None:
                if now - last_audio > max(3.0, self.mic.stall_seconds):
                    raise AudioError("The microphone stopped delivering audio")
                continue
            last_audio = now
            dur = len(chunk) / self.sample_rate
            is_speech = self.detector.is_speech(chunk)

            if not started:
                preroll.append(chunk)
                onset = onset + 1 if is_speech else 0
                if onset >= self.onset_blocks:
                    started = True
                    t_started = now
                    chunks = list(preroll)
                    speech_s = onset * dur
                    silent_s = 0.0
                continue

            chunks.append(chunk)
            if is_speech:
                speech_s += dur
                silent_s = 0.0
            else:
                silent_s += dur
            if speech_s >= self.min_speech and silent_s >= self.silence_duration:
                break

        return np.concatenate(chunks).astype(np.float32) / 32768.0

    def record(self, seconds: float) -> np.ndarray:
        """Fixed-length recording (kept for scripts such as test_mic.py)."""
        sub = self.mic.main
        sub.flush()
        need = int(seconds * self.sample_rate)
        got: list[np.ndarray] = []
        total = 0
        deadline = time.monotonic() + seconds + 3
        while total < need and time.monotonic() < deadline:
            chunk = sub.get(timeout=0.2)
            if chunk is not None:
                got.append(chunk)
                total += len(chunk)
        if not got:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(got)[:need].astype(np.float32) / 32768.0


# --------------------------------------------------------------------------
# Wake word
# --------------------------------------------------------------------------


class WakeWordListener:
    """Always-on listener using openWakeWord ONNX models."""

    def __init__(self, cfg: "Config", mic: MicStream | None = None) -> None:
        self.cfg = cfg
        self.models: list[str] = list(cfg.get("audio.wake_models", ["hey_liei"]))
        self.threshold = float(cfg.get("audio.wake_threshold", 0.5))
        self.cooldown = float(cfg.get("audio.wake_cooldown_seconds", 3))
        # consecutive 80 ms blocks above threshold needed: kills one-block false alarms
        self.patience = max(1, int(cfg.get("audio.wake_patience", 2)))
        self._mic = mic
        self._own_mic = False
        self._model: Any = None

    @property
    def mic(self) -> MicStream:
        if self._mic is None:
            self._mic = MicStream(self.cfg).start()
            self._own_mic = True
        return self._mic

    def _local_model_paths(self, names: list[str]) -> list[str]:
        """Resolve wake names to local ONNX files in models/wake/.

        Li Ei uses a custom wake model (e.g. hey_liei) trained on her own name.
        No bundled third-party wake-word model is used.
        """
        paths: list[str] = []
        for name in names:
            path = self.cfg.path(f"models/wake/{name}.onnx")
            if not path.exists():
                raise WakeWordUnavailable(
                    f"Wake model '{name}' is not installed. Put {name}.onnx in models/wake/, "
                    "or leave audio.wake_models empty and use push-to-talk (press Enter)."
                )
            paths.append(str(path))
        return paths

    def _load(self) -> None:
        if self._model is not None:
            return
        names = [str(n).strip() for n in self.models if str(n).strip()]
        if not names:
            raise WakeWordUnavailable(
                "No wake-word model configured. Li Ei is using push-to-talk (press Enter). "
                "Add a custom hey_liei ONNX model in models/wake/ to enable voice wake."
            )
        try:
            from openwakeword.model import Model  # package name is lowercase
        except ImportError as exc:
            raise WakeWordUnavailable(
                "openwakeword is not installed. Run: pip install openwakeword onnxruntime"
            ) from exc

        errors: list[str] = []
        # openWakeWord 0.6.x uses wakeword_models=; 0.4.x (installed here) uses
        # wakeword_model_paths=. Support both without any network access.
        attempts: tuple[dict[str, Any], ...] = (
            {"wakeword_models": list(names), "inference_framework": "onnx"},
            {"wakeword_model_paths": self._local_model_paths(names)},
        )
        for kwargs in attempts:
            try:
                self._model = Model(**kwargs)
                return
            except Exception as exc:  # noqa: BLE001 - try the other API version
                errors.append(f"{exc.__class__.__name__}: {exc}")
        raise WakeWordUnavailable(
            f"Could not load wake-word models {names}: " + " | ".join(errors)
        )

    def preload(self) -> None:
        self._load()

    def listen(
        self,
        timeout: float | None = None,
        on_detect: Callable[[str], None] | None = None,
        flush: bool = True,
    ) -> str | None:
        """Block until a wake word is detected; return its model name."""
        self._load()
        sub = self.mic.main
        if flush:
            sub.flush()
        last_fired = 0.0
        start = time.monotonic()
        streak = 0
        last_audio = start
        while True:
            now = time.monotonic()
            if timeout is not None and now - start >= timeout:
                return None
            chunk = sub.get(timeout=0.25)
            if chunk is None:
                if now - last_audio > max(3.0, self.mic.stall_seconds):
                    raise AudioError("The microphone stopped delivering audio")
                continue
            last_audio = now
            predictions = self._model.predict(chunk)
            best_name, best = "", 0.0
            for name, scores in predictions.items():
                score = float(np.max(np.asarray(scores)))
                if score > best:
                    best_name, best = name, score
            if best >= self.threshold:
                streak += 1
            else:
                streak = 0
            if streak >= self.patience and (now - last_fired) >= self.cooldown:
                last_fired = now
                try:
                    self._model.reset()  # forget the trigger so it cannot re-fire
                except Exception:  # noqa: BLE001
                    pass
                if on_detect:
                    on_detect(best_name)
                return best_name


# --------------------------------------------------------------------------
# Barge-in (talk over the assistant)
# --------------------------------------------------------------------------


class BargeInMonitor:
    """Watch the mic while Li Ei is talking; call on_speech() if the user talks over her.

    Without hardware echo cancellation the microphone also hears Li Ei's own
    voice.  To avoid interrupting herself this monitor:
      1. ignores the first ``grace`` seconds and *measures* the echo level,
      2. then only fires when the mic is clearly louder than that echo
         (``margin`` x) for ``hold`` seconds.
    Headphones or a speakerphone with built-in AEC make this far more reliable.
    """

    def __init__(
        self,
        cfg: "Config",
        on_speech: Callable[[], None],
        mic: MicStream | None = None,
        threshold: float | None = None,
    ) -> None:
        self.cfg = cfg
        self.threshold = float(
            threshold if threshold is not None
            else cfg.get("conversation.barge_in_threshold", 0.04)
        )
        self.grace = float(cfg.get("conversation.barge_in_grace_seconds", 0.7))
        self.hold = float(cfg.get("conversation.barge_in_hold_seconds", 0.4))
        self.margin = float(cfg.get("conversation.barge_in_margin", 2.5))
        self.on_speech = on_speech
        self._mic = mic
        self._sub: MicSubscription | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.fired = False

    def _run(self, sub: MicSubscription) -> None:
        t0 = time.monotonic()
        echo = 0.0
        loud = 0.0
        while not self._stop.is_set():
            chunk = sub.get(timeout=0.2)
            if chunk is None:
                continue
            level = rms_int16(chunk)
            elapsed = time.monotonic() - t0
            if elapsed < self.grace:
                echo = max(echo, level)
                continue
            limit = max(self.threshold, echo * self.margin)
            if level >= limit:
                loud += len(chunk) / 16000
                if loud >= self.hold and not self.fired:
                    self.fired = True
                    try:
                        self.on_speech()
                    except Exception:  # noqa: BLE001
                        log.exception("Barge-in callback failed")
                    return
            else:
                loud = 0.0

    def start(self) -> None:
        if self._mic is None or self._thread is not None:
            return
        self.fired = False
        self._stop.clear()
        self._sub = self._mic.subscribe(maxsize=40)
        self._thread = threading.Thread(
            target=self._run, args=(self._sub,), name="barge-in", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._sub is not None:
            self._sub.close()
            self._sub = None
