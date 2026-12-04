"""Local speech-to-text with faster-whisper (CTranslate2)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .config import Config

log = logging.getLogger("li_ei_home.stt")

# Whisper invents these when it is fed silence or fan noise. Only whole-transcript
# matches are dropped, and only phrases a person would never say as a command
# (so "thank you" and "bye" are NOT here: the assistant needs them).
_HALLUCINATIONS = {
    "thanks for watching", "thank you for watching", "please subscribe",
    "subtitles by the amara.org community", "you", ".", "...", "[music]",
    "[blank_audio]", "(music)", "[silence]",
}
_PUNCT = re.compile(r"[^\w\s\[\]\(\)\.']+")


def is_hallucination(text: str) -> bool:
    cleaned = _PUNCT.sub("", text.strip().lower()).strip(" .")
    return cleaned in {h.strip(" .") for h in _HALLUCINATIONS} or not cleaned


class STT:
    def __init__(self, cfg: "Config") -> None:
        self.cfg = cfg
        self.size = str(cfg.get("stt.model", "base.en"))
        self.device = str(cfg.get("stt.device", "cpu"))
        self.compute_type = str(cfg.get("stt.compute_type", "int8"))
        self.language = str(cfg.get("stt.language", "en"))
        self.beam_size = int(cfg.get("stt.beam_size", 1))  # 1 = fastest; 5 = slightly more accurate
        self.initial_prompt = cfg.get("stt.initial_prompt", None) or None
        self.min_seconds = float(cfg.get("stt.min_seconds", 0.25))
        self.no_speech_threshold = float(cfg.get("stt.no_speech_threshold", 0.6))
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            log.info("Loading Whisper model %s (%s, %s)", self.size, self.device, self.compute_type)
            self._model = WhisperModel(self.size, device=self.device, compute_type=self.compute_type)
        return self._model

    def preload(self) -> None:
        """Load the model and run one tiny transcription so the first real
        sentence is not delayed by model start-up."""
        try:
            self.transcribe(np.zeros(16000, dtype=np.float32), _warmup=True)
        except Exception as exc:  # noqa: BLE001
            log.warning("STT preload skipped: %s", exc)

    def transcribe(self, audio: np.ndarray, _warmup: bool = False) -> str:
        """Transcribe a float32 mono array sampled at 16 kHz."""
        if audio is None or len(audio) == 0:
            return ""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if not _warmup and len(audio) / 16000 < self.min_seconds:
            return ""
        segments, _ = self._load().transcribe(
            audio,
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=True,
            condition_on_previous_text=False,
            no_speech_threshold=self.no_speech_threshold,
            initial_prompt=self.initial_prompt,
        )
        kept = []
        for segment in segments:
            # drop segments Whisper itself thinks are not speech
            if (
                getattr(segment, "no_speech_prob", 0.0) > self.no_speech_threshold
                and getattr(segment, "avg_logprob", 0.0) < -1.0
            ):
                continue
            kept.append(segment.text.strip())
        text = " ".join(kept).strip()
        if _warmup:
            return text
        if is_hallucination(text):
            log.debug("Dropped probable Whisper hallucination: %r", text)
            return ""
        return text

    def transcribe_file(self, path: str | Path) -> str:
        import soundfile as sf

        audio, sample_rate = sf.read(str(path), dtype="float32")
        if sample_rate != 16000:
            # faster-whisper resamples internally when given a path
            segments, _ = self._load().transcribe(str(path), language=self.language)
            return " ".join(s.text.strip() for s in segments).strip()
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return self.transcribe(audio)
