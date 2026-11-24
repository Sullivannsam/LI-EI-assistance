#!/usr/bin/env python3
"""Show every voice you can select with --voice or tts.voice in config.yaml.

This includes:
  - named presets from config.yaml
  - ANY Piper .onnx file you drop into models/piper/
  - your ElevenLabs voices (if ELEVENLABS_API_KEY is set)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.config import load_config
from modules.tts import TTS

cfg = load_config()
tts = TTS(cfg)
print(f"Current voice: {tts.voice_name}  ({tts.engine})")
print("\nAvailable voices:\n")
for name, detail in sorted(tts.list_voices().items()):
    marker = " <- current" if name == tts.voice_name else ""
    print(f"  {name:<32} {detail}{marker}")

print("\nUse one of:")
print("  python main.py --voice amy")
print("  python main.py --voice elevenlabs:VOICE_ID")
print("  python main.py --voice my_custom.onnx")
print("\nOr set tts.voice in config.yaml to make it permanent.")
