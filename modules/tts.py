"""Text-to-speech with a swappable voice registry.

Voices can be:
  * a named preset from config.yaml  ->  voice: amy
  * any Piper .onnx you drop in models/piper/  ->  voice: my_voice.onnx
  * any ElevenLabs voice id  ->  voice: elevenlabs:<voice_id>

Run `python scripts/list_voices.py` to see everything available.
Playback supports barge-in: call stop() and the current reply halts.
"""

from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Any, TYPE_CHECKING

import requests

if TYPE_CHECKING:
    from .config import Config


def _wav_bytes(pcm: bytes, sample_rate: int, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buffer.getvalue()


def _play(audio_bytes: bytes, cache_path: Path | None, should_stop) -> None:
    """Play bytes with pygame. should_stop() is polled for barge-in."""
    import pygame

    if not pygame.mixer.get_init():
        pygame.mixer.init()
    sound = None
    try:
        sound = pygame.mixer.Sound(io.BytesIO(audio_bytes))
    except Exception:
        if cache_path is not None:
            suffix = (
                ".mp3"
                if audio_bytes[:3] == b"ID3" or audio_bytes[:2] == b"\xff\xfb"
                else ".wav"
            )
            cache_path = cache_path.with_suffix(suffix)
            cache_path.write_bytes(audio_bytes)
            sound = pygame.mixer.Sound(str(cache_path))
    if sound is None:
        raise RuntimeError("Could not decode audio for playback")

    sound.play()
    clock = pygame.time.Clock()
    while pygame.mixer.get_busy() and not should_stop():
        clock.tick(20)
    if should_stop():
        pygame.mixer.stop()


class TTS:
    def __init__(self, cfg: "Config", voice: str | None = None) -> None:
        self.cfg = cfg
        self.cache_dir = cfg.path("data/cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._piper_cache: dict[str, Any] = {}
        self._stop_requested = False
        self.voice_name, self.voice_spec = self.resolve_voice(voice)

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
                "Download one (see SETUP.md) or run python scripts/list_voices.py"
            )
        from piper import PiperVoice

        config_value = str(self.cfg.get("tts.piper.config_path", ""))
        auto_config = model_path.with_suffix(".onnx.json")
        config_path = (
            self.cfg.path(config_value)
            if config_value
            else (auto_config if auto_config.exists() else None)
        )
        voice = (
            PiperVoice.load(str(model_path), config_path=str(config_path))
            if config_path and Path(config_path).exists()
            else PiperVoice.load(str(model_path))
        )
        self._piper_cache[cache_key] = voice
        return voice

    def _piper_audio(self, text: str, spec: dict[str, Any]) -> bytes:
        model_path_str = str(
            spec.get("model_path")
            or self.cfg.get("tts.piper.model_path", "models/piper/en_US-amy-medium.onnx")
        )
        voice = self._piper_voice(model_path_str)
        chunks: list[bytes] = []
        sample_rate = 22050
        for chunk in voice.synthesize(
            text,
            length_scale=float(self.cfg.get("tts.piper.length_scale", 1.0)),
        ):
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
        voice_id = str(
            spec.get("voice_id") or self.cfg.get("tts.elevenlabs.voice_id", "")
        )
        if not voice_id:
            raise RuntimeError("ElevenLabs voice id is empty in config.yaml")
        response = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
            headers={"xi-api-key": api_key, "Accept": "audio/mpeg"},
            json={
                "text": text,
                "model_id": str(
                    spec.get("model_id")
                    or self.cfg.get("tts.elevenlabs.model_id", "eleven_monolingual_v1")
                ),
                "voice_settings": {
                    "stability": float(self.cfg.get("tts.elevenlabs.stability", 0.5)),
                    "similarity_boost": float(
                        self.cfg.get("tts.elevenlabs.similarity_boost", 0.75)
                    ),
                },
            },
            timeout=30,
        )
        response.raise_for_status()
        return response.content

    def _synthesize(self, text: str) -> bytes:
        if self.engine == "elevenlabs":
            return self._elevenlabs_audio(text, self.voice_spec)
        return self._piper_audio(text, self.voice_spec)

    # ---------- public API ----------

    def stop(self) -> None:
        """Barge-in: halt playback immediately."""
        self._stop_requested = True
        try:
            import pygame

            if pygame.mixer.get_init():
                pygame.mixer.stop()
        except ImportError:
            pass

    def speak(self, text: str) -> None:
        if not text or not text.strip():
            return
        self._stop_requested = False
        audio = self._synthesize(text)
        if audio:
            _play(audio, self.cache_dir / "tts_output", lambda: self._stop_requested)

    def synth_to_file(self, text: str, output: str | Path) -> Path:
        audio = self._synthesize(text)
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(audio)
        return target
