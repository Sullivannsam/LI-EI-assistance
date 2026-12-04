#!/usr/bin/env python3
"""Record a sentence and transcribe it with faster-whisper."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.audio import Recorder
from modules.config import load_config
from modules.stt import STT

cfg = load_config()
recorder = Recorder(cfg)
print("Speak now (stops after silence, max 12s)...")
audio = recorder.record_until_silence()
recorder.close()
print(f"Captured {len(audio)/int(cfg.get('audio.sample_rate', 16000)):.1f}s of audio")
stt = STT(cfg)
print("Transcription:", repr(stt.transcribe(audio)))
