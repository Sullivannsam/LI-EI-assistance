"""Shared test helpers. Heavy libraries (sounddevice, insightface, pygame,
faster-whisper) are never imported at module level by the project, so the
test-suite runs on a plain CI machine with no audio hardware."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from modules.config import Config  # noqa: E402


@pytest.fixture
def make_cfg(tmp_path):
    def _make(overrides: dict | None = None) -> Config:
        data: dict = {
            "assistant": {"name": "Li Ei", "wake_word": "hey li ei"},
            "conversation": {"exit_phrases": ["goodbye", "bye"], "idle_timeout_seconds": 1},
            "audio": {"sample_rate": 16000},
            "security": {
                "owners": ["samm"],
                "confirm_for_services": ["lock.*", "alarm_control_panel.*"],
                "confirm_phrases": ["yes", "confirm", "go ahead"],
                "deny_phrases": ["no", "cancel", "stop"],
                "confirm_timeout_seconds": 1,
            },
            "logging": {"file": "data/logs/actions.log"},
            "permissions": {
                "default_guest": {"allow_domains": ["light", "switch"], "deny_services": ["lock.*"]},
                "member": {"allow_domains": ["light", "switch", "climate"], "deny_services": ["lock.*"]},
                "owner": {"allow_domains": ["light", "switch", "climate", "lock", "camera"], "deny_services": []},
            },
            "home_assistant": {"url": "http://ha.test:8123", "token": "t", "timeout": 1},
        }
        if overrides:
            for key, value in overrides.items():
                node = data
                parts = key.split(".")
                for part in parts[:-1]:
                    node = node.setdefault(part, {})
                node[parts[-1]] = value
        return Config(data, root=tmp_path)

    return _make
