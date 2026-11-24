#!/usr/bin/env python3
"""Describe a Home Assistant camera snapshot or a local JPEG file.

Usage:
  python scripts/test_vision.py camera.front_door "Who is at the door?"
  python scripts/test_vision.py --file /path/to/photo.jpg
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.config import load_config
from modules.home_assistant import HomeAssistant
from modules.vision import Vision

parser = argparse.ArgumentParser()
parser.add_argument("entity", nargs="?", help="camera entity id, e.g. camera.front_door")
parser.add_argument("--file", help="use a local image instead of a camera")
parser.add_argument("--question", default="Describe what you see. Be brief and factual.")
args = parser.parse_args()

cfg = load_config()
vision = Vision(cfg)
print(f"Vision backend: {vision.backend}")

if args.file:
    image_path = Path(args.file)
    image = image_path.read_bytes()
    source = str(image_path)
elif args.entity:
    image = HomeAssistant(cfg).camera_snapshot(args.entity)
    source = args.entity
else:
    parser.error("pass a camera entity id or --file")

print(f"Image: {source} ({len(image)} bytes)")
print("Description:", vision.describe(image, args.question))
