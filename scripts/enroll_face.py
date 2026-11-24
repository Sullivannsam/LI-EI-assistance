#!/usr/bin/env python3
"""Enroll your face or a family member's face into the encrypted vault.

Usage:
  python scripts/enroll_face.py samm
  python scripts/enroll_face.py spouse
  python scripts/enroll_face.py --list
  python scripts/enroll_face.py --delete spouse
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from modules.config import load_config
from modules.face import FaceVault

parser = argparse.ArgumentParser()
parser.add_argument("name", nargs="?")
parser.add_argument("--list", action="store_true")
parser.add_argument("--delete", metavar="NAME")
args = parser.parse_args()

cfg = load_config()
vault = FaceVault(cfg)

if args.list:
    print("Enrolled people:", vault.list_people() or "(none)")
    raise SystemExit(0)
if args.delete:
    print("Deleted:", args.name if vault.delete(args.delete) else "not found")
    raise SystemExit(0)
if not args.name:
    parser.error("give a name to enroll")

count = int(cfg.get("face.enrollment_images", 12))
camera_index = int(cfg.get("face.camera_index", 0))
cap = cv2.VideoCapture(camera_index)
if not cap.isOpened():
    raise SystemExit(f"Camera {camera_index} could not be opened")

print(f"Enrolling {args.name}. Look at the camera. Capturing {count} frames...")
frames = []
try:
    for i in range(count):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Camera did not return a frame")
        cv2.imshow("Enroll - press q to cancel", frame)
        frames.append(frame)
        print(f"  frame {i + 1}/{count}")
        if cv2.waitKey(250) & 0xFF == ord("q"):
            break
        time.sleep(0.2)
finally:
    cap.release()
    cv2.destroyAllWindows()

if not frames:
    raise SystemExit("No frames captured")
used = vault.enroll(args.name, frames)
print(f"Enrolled {args.name} using {used} face samples.")
print("People now enrolled:", vault.list_people())
