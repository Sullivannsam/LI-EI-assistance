#!/usr/bin/env python3
"""Test the brain + tools in one shot, without microphone or speakers.

Usage:
  python scripts/test_brain.py "list the devices"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import build_components
from modules.brain import BrainError
from modules.config import load_config

text = " ".join(sys.argv[1:]) or "What devices do I have?"
cfg = load_config()
components = build_components(cfg)
person = "Guest"
permissions = components["guard"].permissions_for(person)
print(f"Brain backend: {components['brain'].backend}")
print(f"Person: {person}")
print(f"Question: {text}")
try:
    print("Answer:", components["brain"].chat(text, person=person, permissions=permissions))
except BrainError as exc:
    print(f"Brain error: {exc}\nWould say aloud: {exc.spoken}")
