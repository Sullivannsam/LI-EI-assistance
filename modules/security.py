"""Safety layer: permission checks, spoken confirmation, audit log.

Every tool call from the brain passes through here before Home Assistant
sees it. Nothing in this module trusts the model's wording.
"""

from __future__ import annotations

import fnmatch
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .audio import Recorder
    from .config import Config
    from .stt import STT
    from .tts import TTS


class ActionGuard:
    def __init__(
        self,
        cfg: "Config",
        recorder: "Recorder | None" = None,
        stt: "STT | None" = None,
        tts: "TTS | None" = None,
    ) -> None:
        self.cfg = cfg
        self.recorder = recorder
        self.stt = stt
        self.tts = tts
        self.sensitive_patterns: list[str] = list(
            cfg.get("security.confirm_for_services", [])
        )
        self.confirm_phrases = [
            p.lower().strip()
            for p in cfg.get("security.confirm_phrases", ["yes", "confirm"])
        ]
        self.deny_phrases = [
            p.lower().strip()
            for p in cfg.get("security.deny_phrases", ["no", "cancel"])
        ]
        self.confirm_timeout = float(
            cfg.get("security.confirm_timeout_seconds", 8)
        )
        self.log_path: Path = cfg.path(
            str(cfg.get("logging.file", "data/logs/actions.log"))
        )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    # ---------- permission checks ----------

    def permissions_for(self, person: str) -> dict[str, Any]:
        """Resolve effective permissions for an identified person."""
        if person and person != "Guest":
            custom = self.cfg.get(f"permissions.{person}")
            if isinstance(custom, dict):
                return custom
            return dict(
                self.cfg.get(
                    "permissions.owner",
                    {"allow_domains": ["light", "switch", "scene", "climate"], "deny_services": []},
                )
            )
        return dict(
            self.cfg.get(
                "permissions.default_guest",
                {"allow_domains": ["light", "switch", "scene"], "deny_services": ["*"]},
            )
        )

    @staticmethod
    def _matches(patterns: list[str], value: str) -> bool:
        return any(fnmatch.fnmatch(value, pattern) for pattern in patterns)

    def check_permission(
        self, person: str, domain: str, service: str
    ) -> tuple[bool, str]:
        permissions = self.permissions_for(person)
        service_name = f"{domain}.{service}"
        if self._matches(list(permissions.get("deny_services", [])), service_name):
            return False, f"{person} is not allowed to run {service_name}"
        allowed_domains = list(permissions.get("allow_domains", []))
        if allowed_domains and domain not in allowed_domains and "*" not in allowed_domains:
            return False, f"{person} is not allowed to use the '{domain}' domain"
        return True, ""

    def is_sensitive(self, domain: str, service: str) -> bool:
        return self._matches(self.sensitive_patterns, f"{domain}.{service}")

    # ---------- spoken confirmation ----------

    def confirm(self, description: str) -> bool:
        """Ask out loud and listen for a yes/no answer.

        If audio/STT/TTS are unavailable, fail closed (return False).
        """
        if self.tts is not None:
            self.tts.speak(f"{description}. Please say yes or no.")
        if self.recorder is None or self.stt is None:
            return False

        seconds = min(self.confirm_timeout, 4.0)
        audio = self.recorder.record(seconds)
        try:
            answer = self.stt.transcribe(audio).lower().strip()
        except Exception as exc:  # noqa: BLE001 - fail closed
            self.log("confirmation", {"description": description}, False, "unknown", str(exc))
            return False

        self.log("confirmation", {"description": description, "heard": answer}, True, "unknown", "")
        for phrase in self.confirm_phrases:
            if phrase in answer:
                return True
        for phrase in self.deny_phrases:
            if phrase in answer:
                return False
        return False

    def authorize(
        self,
        person: str,
        domain: str,
        service: str,
        description: str,
    ) -> tuple[bool, str]:
        """Permission check + optional spoken confirmation. Logs the result."""
        allowed, reason = self.check_permission(person, domain, service)
        if not allowed:
            self.log(f"{domain}.{service}", {"description": description}, False, person, reason)
            return False, reason

        if self.is_sensitive(domain, service):
            if not self.confirm(description):
                reason = "No spoken confirmation received"
                self.log(f"{domain}.{service}", {"description": description}, False, person, reason)
                return False, reason

        self.log(f"{domain}.{service}", {"description": description}, True, person, "")
        return True, ""

    # ---------- audit log ----------

    def log(
        self,
        action: str,
        details: dict[str, Any],
        allowed: bool,
        person: str,
        reason: str = "",
    ) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "person": person,
            "allowed": bool(allowed),
            "reason": reason,
            "details": details,
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
