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
from modules.face import FaceUnavailable, FaceVault

parser = argparse.ArgumentParser()
parser.add_argument("name", nargs="?")
parser.add_argument("--list", action="store_true")
parser.add_argument("--delete", metavar="NAME")
args = parser.parse_args()

cfg = load_config()
vault = FaceVault(cfg)
if vault.load_error:
    raise SystemExit(f"The face vault cannot be used: {vault.load_error}")

if args.list:
    print("Enrolled people:", vault.list_people() or "(none)")
    raise SystemExit(0)
if args.delete:
    print("Deleted:" if vault.delete(args.delete) else "Not found:", args.delete)
    raise SystemExit(0)
if not args.name:
    parser.error("give a name to enroll")

count = int(cfg.get("face.enrollment_images", 12))
camera_index = int(cfg.get("face.camera_index", 0))
cap = cv2.VideoCapture(camera_index)
if not cap.isOpened():
    raise SystemExit(f"Camera {camera_index} could not be opened")

print(f"Enrolling {args.name}. Look at the camera and slowly turn your head a little.")
print("Good light on your face, 0.5-1.5 m from the camera. Capturing...")
for _ in range(10):          # let the webcam's auto-exposure settle
    cap.read()
frames = []
show = True
try:
    for i in range(count):
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("Camera did not return a frame")
        frames.append(frame)
        print(f"  frame {i + 1}/{count}")
        if show:
            try:
                cv2.imshow("Enroll - press q to cancel", frame)
                if cv2.waitKey(250) & 0xFF == ord("q"):
                    break
            except cv2.error:   # no display (headless / SSH)
                show = False
        time.sleep(0.25)
finally:
    cap.release()
    if show:
        cv2.destroyAllWindows()

if not frames:
    raise SystemExit("No frames captured")
try:
    used = vault.enroll(args.name, frames)
except (ValueError, FaceUnavailable) as exc:
    raise SystemExit(f"Could not enroll: {exc}")
print(f"Enrolled {args.name} using {used} face samples.")
print("People now enrolled:", vault.list_people())
print(f"Tip: to give {args.name} owner rights add the name to security.owners in config.yaml.")
print("Then run: python scripts/test_face.py   to check recognition works for you.")
