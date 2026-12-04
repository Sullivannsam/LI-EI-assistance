"""Text-to-speech with a swappable voice registry.

Voices can be:
  * a named preset from config.yaml  ->  voice: amy
  * any Piper .onnx you drop in models/piper/  ->  voice: my_voice.onnx
  * any ElevenLabs voice id  ->  voice: elevenlabs:<voice_id>

Run `python scripts/list_voices.py` to see everything available.

Reliability
-----------
* speech is streamed sentence by sentence: the first sentence is synthesised
  and played while the rest is still being generated (or still arriving from
  the language model), so the first words come out in about a second
* if ElevenLabs fails (offline, quota, bad key) we fall back to local Piper
  and stay on Piper for a minute instead of timing out on every sentence
* speak() never raises: a TTS failure prints the text instead of crashing
* playback supports barge-in: call stop() and the current reply halts
"""

from __future__ import annotations

import io
import logging
import math
import queue
import re
import struct
import threading
import time
import wave
from pathlib import Path
from typing import Any, TYPE_CHECKING

import requests

if TYPE_CHECKING:
    from .config import Config

log = logging.getLogger("li_ei_home.tts")

_SENTENCE_END = re.compile(r"(?<=[.!?\u2026])\s+|\n+")


class TTSError(RuntimeError):
    pass


def split_sentences(text: str, min_chars: int = 24) -> list[str]:
    """Split into speakable chunks; very short pieces are merged with the next."""
    parts = [p.strip() for p in _SENTENCE_END.split(text.strip()) if p and p.strip()]
    merged: list[str] = []
    carry = ""
    for part in parts:
        carry = f"{carry} {part}".strip() if carry else part
        if len(carry) >= min_chars:
            merged.append(carry)
            carry = ""
    if carry:
        if merged and len(carry) < min_chars:
            merged[-1] = f"{merged[-1]} {carry}"
        else:
            merged.append(carry)
    return merged


class SentenceBuffer:
    """Turn a stream of text fragments into complete, speakable sentences.

    A boundary only counts once the text before it is at least ``min_chars``
    long, so "Sure." is joined with the sentence after it instead of being
    spoken as a lonely word.
    """

    def __init__(self, min_chars: int = 24) -> None:
        self.min_chars = min_chars
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        while True:
            cut = None
            for match in _SENTENCE_END.finditer(self._buf):
                if len(self._buf[: match.start()].strip()) >= self.min_chars:
                    cut = match
                    break
            if cut is None:
                return out
            out.append(self._buf[: cut.start()].strip())
            self._buf = self._buf[cut.end():]

    def flush(self) -> list[str]:
        rest, self._buf = self._buf.strip(), ""
        return [rest] if rest else []


def _wav_bytes(pcm: bytes, sample_rate: int, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buffer.getvalue()


def make_beep(freq: float = 880.0, seconds: float = 0.12, rate: int = 22050) -> bytes:
    """A short soft 'I'm listening' tone (no TTS needed, plays instantly)."""
    n = int(rate * seconds)
    frames = bytearray()
    for i in range(n):
        envelope = math.sin(math.pi * i / n)  # fade in/out, no click
        frames += struct.pack("<h", int(9000 * envelope * math.sin(2 * math.pi * freq * i / rate)))
    return _wav_bytes(bytes(frames), rate)


def _load_sound(audio_bytes: bytes, cache_path: Path | None):
    import pygame

    if not pygame.mixer.get_init():
        pygame.mixer.init()
    try:
        return pygame.mixer.Sound(io.BytesIO(audio_bytes))
    except Exception:  # noqa: BLE001 - mp3 from ElevenLabs needs a file on some builds
        if cache_path is None:
            raise
        suffix = ".mp3" if audio_bytes[:3] == b"ID3" or audio_bytes[:2] == b"\xff\xfb" else ".wav"
        target = cache_path.with_suffix(suffix)
        target.write_bytes(audio_bytes)
        return pygame.mixer.Sound(str(target))


def _play(audio_bytes: bytes, cache_path: Path | None, should_stop) -> None:
    """Play bytes with pygame. should_stop() is polled for barge-in."""
    import pygame

    sound = _load_sound(audio_bytes, cache_path)
    channel = sound.play()
    if channel is None:
        raise TTSError("No free audio channel")
    clock = pygame.time.Clock()
    while channel.get_busy() and not should_stop():
        clock.tick(30)
    if should_stop():
        channel.stop()


class SpeechStream:
    """Speak text as it arrives. feed() text, then finish() to wait for the end."""

    _DONE = object()

    def __init__(self, tts: "TTS") -> None:
        self.tts = tts
        self._buffer = SentenceBuffer()
        self._text_q: queue.Queue[Any] = queue.Queue()
        self._audio_q: queue.Queue[Any] = queue.Queue(maxsize=3)
        self.spoken_any = False
        self._synth = threading.Thread(target=self._synth_loop, daemon=True, name="tts-synth")
        self._play = threading.Thread(target=self._play_loop, daemon=True, name="tts-play")
        tts._reset_stop()
        self._synth.start()
        self._play.start()

    def feed(self, delta: str) -> None:
        for sentence in self._buffer.feed(delta):
            self._text_q.put(sentence)

    def _synth_loop(self) -> None:
        while True:
            item = self._text_q.get()
            if item is self._DONE:
                self._audio_q.put(self._DONE)
                return
            if self.tts.stop_requested:
                continue
            try:
                audio = self.tts._synthesize(item)
            except Exception as exc:  # noqa: BLE001
                log.error("Speech synthesis failed (%s); printing instead", exc)
                print(f"[voice unavailable] {item}")
                continue
            if audio:
                self._audio_q.put((item, audio))

    def _play_loop(self) -> None:
        while True:
            item = self._audio_q.get()
            if item is self._DONE:
                return
            if self.tts.stop_requested:
                continue
            _, audio = item
            try:
                _play(audio, self.tts.cache_dir / "tts_output", lambda: self.tts.stop_requested)
                self.spoken_any = True
            except Exception as exc:  # noqa: BLE001 - no speaker / device busy
                log.error("Audio playback failed: %s", exc)

    def finish(self, timeout: float = 120.0) -> None:
        for sentence in self._buffer.flush():
            self._text_q.put(sentence)
        self._text_q.put(self._DONE)
        self._synth.join(timeout)
        self._play.join(timeout)


class TTS:
    def __init__(self, cfg: "Config", voice: str | None = None) -> None:
        self.cfg = cfg
        self.cache_dir = cfg.path("data/cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._piper_cache: dict[str, Any] = {}
        self._stop = threading.Event()
        self._remote_down_until = 0.0
        self._phrases: dict[tuple[str, str], bytes] = {}
        self.voice_name, self.voice_spec = self.resolve_voice(voice)

    @property
    def stop_requested(self) -> bool:
        return self._stop.is_set()

    def _reset_stop(self) -> None:
        self._stop.clear()

    # ---------- voice registry ----------

    def resolve_voice(self, voice: str | None = None) -> tuple[str, dict[str, Any]]:
        """Resolve a voice name/path/id into an engine spec."""
        selected = str(
            voice
            if voice is not None
            else self.cfg.get("tts.voice", "") or self.cfg.get("tts.engine", "piper")
        ).strip()

        presets = self.cfg.get("tts.voices", {}) or {}
        if selected in presets and isinstance(presets[selected], dict):
            spec = dict(presets[selected])
            spec.setdefault("engine", "piper")
            return selected, spec

        if selected.startswith("elevenlabs:"):
            return selected, {
                "engine": "elevenlabs",
                "voice_id": selected.split(":", 1)[1],
            }
        if selected.startswith("piper:"):
            return selected, {
                "engine": "piper",
                "model_path": selected.split(":", 1)[1],
            }

        if selected.lower().endswith(".onnx"):
            return Path(selected).stem, {"engine": "piper", "model_path": selected}

        if selected.lower() in {"piper", "elevenlabs"}:
            return selected, {"engine": selected.lower()}

        # Unknown name: fall back to the legacy piper path so nothing breaks.
        return selected, {
            "engine": self.cfg.get("tts.engine", "piper"),
            "model_path": str(self.cfg.get("tts.piper.model_path", "")),
        }

    def set_voice(self, voice: str) -> None:
        """Swap voice at runtime: tts.set_voice('nova')."""
        self.voice_name, self.voice_spec = self.resolve_voice(voice)
        self._stop_requested = False

    def list_voices(self) -> dict[str, str]:
        """Return {voice name: engine/details} for every selectable voice."""
        voices: dict[str, str] = {}

        presets = self.cfg.get("tts.voices", {}) or {}
        for name, spec in presets.items():
            if isinstance(spec, dict):
                engine = str(spec.get("engine", "piper"))
                detail = spec.get("voice_id") or spec.get("model_path") or ""
                voices[str(name)] = f"{engine}: {detail}"

        piper_dir = self.cfg.path("models/piper")
        if piper_dir.exists():
            for model in sorted(piper_dir.glob("*.onnx")):
                voices[model.name] = f"piper: {model}"

        api_key = self.cfg.env("ELEVENLABS_API_KEY", "")
        if api_key:
            try:
                response = requests.get(
                    "https://api.elevenlabs.io/v1/voices",
                    headers={"xi-api-key": api_key},
                    timeout=10,
                )
                if response.ok:
                    for item in response.json().get("voices", []):
                        name = str(item.get("name", "unknown"))
                        voices[f"elevenlabs:{item.get('voice_id')}"] = (
                            f"elevenlabs: {name}"
                        )
            except requests.RequestException:
                pass  # offline / invalid key: local voices still work
        return voices

    @property
    def engine(self) -> str:
        return str(self.voice_spec.get("engine", "piper"))

    # ---------- backends ----------

    def _piper_voice(self, model_path_str: str):
        model_path = self.cfg.path(model_path_str)
        cache_key = str(model_path)
        if cache_key in self._piper_cache:
            return self._piper_cache[cache_key]
        if not model_path.exists():
            raise FileNotFoundError(
                f"Piper model not found: {model_path}\n"
                "Run: python scripts/setup_models.py   (downloads a default voice)"
            )
        from piper import PiperVoice

        config_value = str(self.cfg.get("tts.piper.config_path", ""))
        auto_config = Path(str(model_path) + ".json")  # voice.onnx -> voice.onnx.json
        config_path = (
            self.cfg.path(config_value) if config_value
            else (auto_config if auto_config.exists() else None)
        )
        if config_path and Path(config_path).exists():
            voice = PiperVoice.load(str(model_path), config_path=str(config_path))
        else:
            voice = PiperVoice.load(str(model_path))
        self._piper_cache[cache_key] = voice
        return voice

    def _default_piper_model(self) -> str:
        return str(self.cfg.get("tts.piper.model_path", "models/piper/en_US-amy-medium.onnx"))

    def _piper_audio(self, text: str, spec: dict[str, Any]) -> bytes:
        from piper import SynthesisConfig  # piper-tts >= 1.3 API

        voice = self._piper_voice(str(spec.get("model_path") or self._default_piper_model()))
        speaker = self.cfg.get("tts.piper.speaker", None)
        syn = SynthesisConfig(
            length_scale=float(self.cfg.get("tts.piper.length_scale", 1.0)),
            speaker_id=int(speaker) if speaker not in (None, "") and int(speaker) > 0 else None,
        )
        chunks: list[bytes] = []
        sample_rate = 22050
        for chunk in voice.synthesize(text, syn_config=syn):
            pcm = getattr(chunk, "audio_int16_bytes", None)
            if pcm is None:
                raw = getattr(chunk, "audio_int16_array", None)
                pcm = raw.tobytes() if hasattr(raw, "tobytes") else b""
            rate = getattr(chunk, "sample_rate", None)
            if rate:
                sample_rate = int(rate)
            if pcm:
                chunks.append(pcm)
        return _wav_bytes(b"".join(chunks), sample_rate) if chunks else b""

    def _elevenlabs_audio(self, text: str, spec: dict[str, Any]) -> bytes:
        api_key = self.cfg.require_env("ELEVENLABS_API_KEY")
        voice_id = str(spec.get("voice_id") or self.cfg.get("tts.elevenlabs.voice_id", ""))
        if not voice_id:
            raise TTSError("ElevenLabs voice id is empty in config.yaml")
        response = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
            headers={"xi-api-key": api_key, "Accept": "audio/mpeg"},
            json={
                "text": text,
                "model_id": str(spec.get("model_id") or self.cfg.get("tts.elevenlabs.model_id", "eleven_flash_v2_5")),
                "voice_settings": {
                    "stability": float(self.cfg.get("tts.elevenlabs.stability", 0.5)),
                    "similarity_boost": float(self.cfg.get("tts.elevenlabs.similarity_boost", 0.75)),
                },
            },
            timeout=float(self.cfg.get("tts.elevenlabs.timeout", 10)),
        )
        response.raise_for_status()
        return response.content

    def _synthesize(self, text: str) -> bytes:
        key = (self.voice_name, text)
        if len(text) <= 40 and key in self._phrases:
            return self._phrases[key]
        audio = self._synthesize_uncached(text)
        if audio and len(text) <= 40:
            if len(self._phrases) >= 32:
                self._phrases.pop(next(iter(self._phrases)))
            self._phrases[key] = audio
        return audio

    def _synthesize_uncached(self, text: str) -> bytes:
        if self.engine == "elevenlabs" and time.monotonic() >= self._remote_down_until:
            try:
                return self._elevenlabs_audio(text, self.voice_spec)
            except Exception as exc:  # noqa: BLE001 - offline, quota, bad key...
                self._remote_down_until = time.monotonic() + 60
                log.warning("ElevenLabs failed (%s); using local Piper for the next 60 s", exc)
        spec = self.voice_spec if self.engine == "piper" else {"model_path": self._default_piper_model()}
        try:
            return self._piper_audio(text, spec)
        except Exception as exc:  # noqa: BLE001
            raise TTSError(f"No working voice: {exc}") from exc

    def preload(self) -> None:
        """Load the local voice at startup so the first reply is not slow."""
        try:
            spec = self.voice_spec if self.engine == "piper" else {"model_path": self._default_piper_model()}
            self._piper_voice(str(spec.get("model_path") or self._default_piper_model()))
        except Exception as exc:  # noqa: BLE001
            log.warning("TTS preload skipped: %s", exc)

    # ---------- public API ----------

    def stop(self) -> None:
        """Barge-in: halt playback immediately."""
        self._stop.set()
        try:
            import pygame

            if pygame.mixer.get_init():
                pygame.mixer.stop()
        except ImportError:
            pass

    def start_stream(self) -> SpeechStream:
        return SpeechStream(self)

    def speak(self, text: str, raise_errors: bool = False) -> bool:
        """Speak text (blocking). Returns True if audio played. Never raises by default."""
        if not text or not text.strip():
            return False
        if raise_errors:
            audio = self._synthesize(text)
            if audio:
                self._reset_stop()
                _play(audio, self.cache_dir / "tts_output", lambda: self._stop.is_set())
                return True
            return False
        stream = self.start_stream()
        stream.feed(text)
        stream.finish()
        return stream.spoken_any

    def beep(self) -> None:
        """Instant, non-blocking 'listening' tone."""
        try:
            sound = _load_sound(make_beep(), None)
            sound.play()
        except Exception as exc:  # noqa: BLE001 - a missing beep is not worth an error
            log.debug("Beep skipped: %s", exc)

    def synth_to_file(self, text: str, output: str | Path) -> Path:
        audio = self._synthesize(text)
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(audio)
        return target
