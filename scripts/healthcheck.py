#!/usr/bin/env python3
"""Exit 0 if the assistant's heartbeat is fresh and healthy, 1 otherwise.

Handy for monitoring or a container HEALTHCHECK:
    python scripts/healthcheck.py && echo fine
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.config import load_config
from modules.health import check_health_file

cfg = load_config()
ok, message = check_health_file(cfg.path(str(cfg.get("health.file", "data/health.json"))))
print(message)
sys.exit(0 if ok else 1)
