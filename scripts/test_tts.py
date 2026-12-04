#!/usr/bin/env python3
"""Speak a test sentence, optionally with a chosen voice.

Usage:
  python scripts/test_tts.py hello there
  python scripts/test_tts.py --voice nova hello there
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.config import load_config
from modules.tts import TTS

parser = argparse.ArgumentParser()
parser.add_argument("--voice", help="voice name from config.yaml or list_voices.py")
parser.add_argument("text", nargs="*")
args = parser.parse_args()

cfg = load_config()
tts = TTS(cfg, voice=args.voice)
text = " ".join(args.text) or "Hello, I am Li Ei. I am ready."
print(f"Voice: {tts.voice_name} ({tts.engine})")
print(f"Speaking: {text}")
tts.speak(text, raise_errors=True)
print("Done.")
