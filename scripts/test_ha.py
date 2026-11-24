#!/usr/bin/env python3
"""Test Home Assistant: print devices, optionally call a service.

Usage:
  python scripts/test_ha.py
  python scripts/test_ha.py light.turn_on light.living_room
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.config import load_config
from modules.home_assistant import HomeAssistant

cfg = load_config()
ha = HomeAssistant(cfg)
print(f"Home Assistant: {ha.base_url}")
print("\nDevices:")
print(ha.device_summary(force=True))

if len(sys.argv) == 3:
    service_full, entity = sys.argv[1], sys.argv[2]
    domain, service = service_full.split(".", 1)
    print(f"\nCalling {domain}.{service} on {entity} ...")
    print(ha.call_service(domain, service, entity))
