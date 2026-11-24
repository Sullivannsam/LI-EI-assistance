#!/usr/bin/env python3
"""List audio devices, record 3 seconds and play it back."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import sounddevice as sd

from modules.config import load_config

cfg = load_config()
print("Available audio devices:")
print(sd.query_devices())
rate = int(cfg.get("audio.sample_rate", 16000))
print(f"\nRecording 3 seconds at {rate} Hz from default input...")
audio = sd.rec(int(3 * rate), samplerate=rate, channels=1, dtype="float32")
sd.wait()
rms = float(np.sqrt(np.mean(np.asarray(audio) ** 2)))
print(f"Recorded {len(audio)} samples, RMS={rms:.4f}")
if rms < 0.001:
    print("WARNING: almost silent. Check microphone permissions/volume.")
print("Playing back...")
sd.play(audio, samplerate=rate)
sd.wait()
print("Mic OK.")
