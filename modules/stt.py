"""Local speech-to-text with faster-whisper (CTranslate2)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .config import Config


class STT:
    def __init__(self, cfg: "Config") -> None:
        self.cfg = cfg
        self.size = str(cfg.get("stt.model", "base.en"))
        self.device = str(cfg.get("stt.device", "cpu"))
        self.compute_type = str(cfg.get("stt.compute_type", "int8"))
        self.language = str(cfg.get("stt.language", "en"))
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.size, device=self.device, compute_type=self.compute_type
            )
        return self._model

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe a float32 mono array sampled at 16 kHz."""
        if audio is None or len(audio) == 0:
            return ""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        segments, _ = self._load().transcribe(
            audio,
            language=self.language,
            beam_size=5,
            vad_filter=True,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

    def transcribe_file(self, path: str | Path) -> str:
        import soundfile as sf

        audio, sample_rate = sf.read(str(path), dtype="float32")
        if sample_rate != 16000:
            # faster-whisper resamples internally when given a path, so for
            # files we let it handle resampling by transcribing the file.
            segments, _ = self._load().transcribe(str(path), language=self.language)
            return " ".join(s.text.strip() for s in segments).strip()
        return self.transcribe(audio)
