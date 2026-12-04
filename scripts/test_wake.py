#!/usr/bin/env python3
"""Listen for the wake word for 30 seconds and print detections."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.audio import WakeWordListener, WakeWordUnavailable
from modules.config import load_config

cfg = load_config()
listener = WakeWordListener(cfg)
print(f"Models: {listener.models}, threshold={listener.threshold}")
print("Listening for 30 seconds. Say your wake word...")


def on_detect(name: str) -> None:
    print(f"DETECTED: {name}")


try:
    result = listener.listen(timeout=30, on_detect=on_detect)
except WakeWordUnavailable as exc:
    raise SystemExit(f"Wake word could not start: {exc}")
print("Result:", result or "no detection in 30s")
listener.mic.stop()
