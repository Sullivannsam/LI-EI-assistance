#!/usr/bin/env python3
"""Download every model Li Ei needs (run once, needs internet).

  * openWakeWord models  (the pip package does NOT include them)
  * a Piper voice        (models/piper/*.onnx + .onnx.json)
  * the Whisper speech-recognition model
  * the InsightFace face model (only if face.enabled)
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.config import load_config  # noqa: E402

cfg = load_config()
problems = 0


def step(title: str) -> None:
    print(f"\n== {title}")


step("Wake word models")
names = list(cfg.get("audio.wake_models", []))
if not names:
    print("SKIP: no voice wake model configured - Li Ei uses push-to-talk (press Enter).")
else:
    for name in names:
        path = cfg.path(f"models/wake/{name}.onnx")
        if path.exists():
            print("OK:", path.name)
        else:
            problems += 1
            print(f"FAILED: {name} - put a custom {name}.onnx in models/wake/ "
                  "(voice wake needs a model trained on 'Hey Li Ei'; otherwise use push-to-talk).")

step("Piper voice")
try:
    model = cfg.path(str(cfg.get("tts.piper.model_path", "models/piper/en_US-amy-medium.onnx")))
    if model.exists():
        print("Already present:", model.name)
    else:
        model.parent.mkdir(parents=True, exist_ok=True)
        voice_id = model.name.removesuffix(".onnx")
        subprocess.run(
            [sys.executable, "-m", "piper.download_voices", voice_id, "--download-dir", str(model.parent)],
            check=True,
        )
        print("OK:", model.name)
except Exception as exc:  # noqa: BLE001
    problems += 1
    print("FAILED:", exc, "\nYou can also download a voice by hand from https://huggingface.co/rhasspy/piper-voices")

step("Speech recognition (Whisper)")
try:
    from faster_whisper import WhisperModel

    size = str(cfg.get("stt.model", "base.en"))
    WhisperModel(size, device=str(cfg.get("stt.device", "cpu")), compute_type=str(cfg.get("stt.compute_type", "int8")))
    print("OK:", size)
except Exception as exc:  # noqa: BLE001
    problems += 1
    print("FAILED:", exc)

if cfg.get("face.enabled", True):
    step("Face model (InsightFace)")
    try:
        from modules.face import FaceVault

        vault = FaceVault(cfg)
        vault._analysis()
        print("OK")
    except Exception as exc:  # noqa: BLE001
        problems += 1
        print("FAILED:", exc)

print("\nDone." if not problems else f"\nFinished with {problems} problem(s). Fix them and run this again.")
sys.exit(1 if problems else 0)
