#!/usr/bin/env python3
"""Calibrate face recognition for YOUR camera and lighting.

Stand in front of the camera for ~10 s. For every frame it prints the
similarity to each enrolled person. Then let someone else stand there.
Pick face.similarity_threshold in config.yaml between the two groups:
  - your own scores should sit comfortably ABOVE the threshold
  - a stranger's best score should sit clearly BELOW it
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.config import load_config
from modules.face import FaceVault, capture_frames

cfg = load_config()
vault = FaceVault(cfg)
if not vault.available:
    raise SystemExit(f"Face recognition unavailable: {vault.load_error or 'disabled in config'}")
if not vault.people:
    raise SystemExit("Nobody is enrolled. Run: python scripts/enroll_face.py <name>")

print(f"Enrolled: {vault.list_people()}   threshold = {vault.threshold}   margin = {vault.margin}")
print("Looking at the camera for ~10 seconds...\n")
best_seen: dict[str, list[float]] = {}
end = time.time() + 10
while time.time() < end:
    try:
        frame = capture_frames(vault.camera_index, count=1, warmup=2)[0]
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Camera problem: {exc}")
    scores = vault.scores(frame)
    if not scores:
        print("  no usable face in frame (too small / dark / blurry)")
        continue
    for name, value in scores.items():
        best_seen.setdefault(name, []).append(value)
    decision = vault.recognize(frame)
    line = "  ".join(f"{n}={v:.2f}" for n, v in sorted(scores.items()))
    print(f"  {line}   ->  {decision.name}" + (f"  ({decision.note})" if decision.note else ""))
    time.sleep(0.4)

print("\nSummary (min / mean / max):")
for name, values in best_seen.items():
    print(f"  {name}: {min(values):.2f} / {sum(values)/len(values):.2f} / {max(values):.2f}")
