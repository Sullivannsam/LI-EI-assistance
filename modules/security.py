"""Safety layer: permission checks, spoken confirmation, audit log.

Every tool call from the brain passes through here before Home Assistant
sees it. Nothing in this module trusts the model's wording.

Who gets what
-------------
  Guest                      -> permissions.default_guest
  enrolled + in security.owners (or has its own permissions.<name> block)
                             -> permissions.<name> / permissions.owner
  enrolled, anyone else      -> permissions.member   (NOT owner)
"""

from __future__ import annotations

import fnmatch
import json
import logging
import re
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from .audio import Recorder
    from .config import Config
    from .stt import STT
    from .tts import TTS

log = logging.getLogger("li_ei_home.security")

_WORDS = re.compile(r"[a-z0-9']+")

DEFAULT_MEMBER = {
    "allow_domains": ["light", "switch", "scene", "climate"],
    "deny_services": ["lock.*", "alarm_control_panel.*"],
}


def _tokens(text: str) -> list[str]:
    return _WORDS.findall(text.lower())


def contains_phrase(text: str, phrases: list[str]) -> bool:
    """True if any phrase appears in text as WHOLE WORDS ('no' != 'know')."""
    words = _tokens(text)
    for phrase in phrases:
        target = _tokens(phrase)
        if not target:
            continue
        for i in range(len(words) - len(target) + 1):
            if words[i : i + len(target)] == target:
                return True
    return False


def parse_confirmation(
    heard: str, confirm_phrases: list[str], deny_phrases: list[str]
) -> bool:
    """Whole-word matching, and any denial wins ('yes... no wait' -> False)."""
    if contains_phrase(heard, deny_phrases):
        return False
    return contains_phrase(heard, confirm_phrases)


class AuditLog:
    """Append-only JSON-lines log that rotates itself (no unbounded growth)."""

    def __init__(self, path: Path, max_bytes: int = 2_000_000, backups: int = 3) -> None:
        self.path = path
        self.max_bytes = max_bytes
        self.backups = backups
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _rotate(self) -> None:
        for i in range(self.backups, 0, -1):
            src = self.path.with_name(f"{self.path.name}.{i}")
            dst = self.path.with_name(f"{self.path.name}.{i + 1}")
            if src.exists():
                if i == self.backups:
                    src.unlink()
                else:
                    src.replace(dst)
        if self.path.exists():
            self.path.replace(self.path.with_name(f"{self.path.name}.1"))

    def write(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            try:
                if self.path.exists() and self.path.stat().st_size > self.max_bytes:
                    self._rotate()
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
            except OSError as exc:  # never let a full disk stop the assistant
                log.error("Audit log write failed: %s", exc)


class ActionGuard:
    def __init__(
        self,
        cfg: "Config",
        recorder: "Recorder | None" = None,
        stt: "STT | None" = None,
        tts: "TTS | None" = None,
        identity_refresher: Callable[[], str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cfg = cfg
        self.recorder = recorder
        self.stt = stt
        self.tts = tts
        self.identity_refresher = identity_refresher
        self._clock = clock
        self.sensitive_patterns: list[str] = list(cfg.get("security.confirm_for_services", []))
        self.confirm_phrases = [p.lower().strip() for p in cfg.get("security.confirm_phrases", ["yes", "confirm"])]
        self.deny_phrases = [p.lower().strip() for p in cfg.get("security.deny_phrases", ["no", "cancel"])]
        self.confirm_timeout = float(cfg.get("security.confirm_timeout_seconds", 8))
        self.owners = {str(n).lower() for n in (cfg.get("security.owners", []) or [])}
        self.max_per_minute = int(cfg.get("security.max_actions_per_minute", 20))
        self._recent: deque[float] = deque()
        self.audit = AuditLog(
            cfg.path(str(cfg.get("logging.file", "data/logs/actions.log"))),
            max_bytes=int(cfg.get("logging.max_bytes", 2_000_000)),
            backups=int(cfg.get("logging.backups", 3)),
        )
        self.log_path: Path = self.audit.path

    # ---------- permission checks ----------

    def permissions_for(self, person: str) -> dict[str, Any]:
        """Resolve effective permissions. Unknown/guest -> least privilege."""
        if person and person != "Guest":
            custom = self.cfg.get(f"permissions.{person}")
            if isinstance(custom, dict):
                return dict(custom)
            if person.lower() in self.owners:
                return dict(self.cfg.get("permissions.owner", {"allow_domains": [], "deny_services": []}))
            return dict(self.cfg.get("permissions.member", DEFAULT_MEMBER))
        return dict(
            self.cfg.get(
                "permissions.default_guest",
                {"allow_domains": ["light", "switch", "scene"], "deny_services": ["*"]},
            )
        )

    @staticmethod
    def _matches(patterns: list[str], value: str) -> bool:
        return any(fnmatch.fnmatch(value, pattern) for pattern in patterns)

    def check_permission(self, person: str, domain: str, service: str) -> tuple[bool, str]:
        permissions = self.permissions_for(person)
        service_name = f"{domain}.{service}"
        if self._matches(list(permissions.get("deny_services", [])), service_name):
            return False, f"{person} is not allowed to run {service_name}"
        allowed_domains = list(permissions.get("allow_domains", []))
        if "*" not in allowed_domains and domain not in allowed_domains:
            return False, f"{person} is not allowed to use the '{domain}' domain"
        return True, ""

    def is_sensitive(self, domain: str, service: str) -> bool:
        return self._matches(self.sensitive_patterns, f"{domain}.{service}")

    def _rate_ok(self) -> bool:
        """Cap actions per minute so a confused model loop cannot flap devices."""
        if self.max_per_minute <= 0:
            return True
        now = self._clock()
        while self._recent and now - self._recent[0] > 60:
            self._recent.popleft()
        if len(self._recent) >= self.max_per_minute:
            return False
        self._recent.append(now)
        return True

    # ---------- spoken confirmation ----------

    def can_confirm(self) -> bool:
        """True when Li Ei can actually ask out loud and hear the answer."""
        return self.recorder is not None and self.stt is not None

    def confirm_optional(
        self, description: str, person: str = "unknown", default: bool = True
    ) -> bool:
        """Ask when a mic is available; otherwise use ``default``.

        Used for courtesy prompts such as "shall I read this?" - destructive
        actions never use this, they always require a real spoken answer.
        """
        if not self.can_confirm():
            return default
        return self.confirm(description, person)

    def confirm(self, description: str, person: str = "unknown") -> bool:
        """Ask out loud and listen for a yes/no answer. Fails closed."""
        if self.tts is not None:
            try:
                self.tts.speak(f"{description}. Please say yes or no.")
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not speak confirmation prompt: %s", exc)

        # Text fallback for --chat / Docker / no-mic environments.
        if self.recorder is None or self.stt is None:
            try:
                import sys
                if sys.stdin is not None and sys.stdin.isatty():
                    print(f"{description}")
                    heard = input("Confirm (yes/no): ").strip()
                else:
                    return False
            except Exception as exc:  # noqa: BLE001 - fail closed
                self.log("confirmation", {"description": description}, False, person, str(exc))
                return False
            approved = parse_confirmation(heard, self.confirm_phrases, self.deny_phrases)
            self.log(
                "confirmation", {"description": description, "heard": heard, "mode": "text"},
                approved, person, "" if approved else "not approved",
            )
            return approved

        try:
            audio = self.recorder.record_until_silence(
                max_seconds=self.confirm_timeout,
                wait_for_speech=self.confirm_timeout,
                flush=True,
            )
            heard = self.stt.transcribe(audio).strip() if len(audio) else ""
        except Exception as exc:  # noqa: BLE001 - fail closed
            self.log("confirmation", {"description": description}, False, person, str(exc))
            return False
        approved = parse_confirmation(heard, self.confirm_phrases, self.deny_phrases)
        self.log(
            "confirmation", {"description": description, "heard": heard},
            approved, person, "" if approved else "not approved",
        )
        return approved

    def authorize(
        self,
        person: str,
        domain: str,
        service: str,
        description: str,
        entity_id: str | None = None,
    ) -> tuple[bool, str]:
        """Permission check + rate limit + optional spoken confirmation. Logs the result."""
        details = {"description": description, "entity_id": entity_id}
        allowed, reason = self.check_permission(person, domain, service)
        if not allowed:
            self.log(f"{domain}.{service}", details, False, person, reason)
            return False, reason

        if not self._rate_ok():
            reason = "Too many actions in the last minute; slowing down for safety"
            self.log(f"{domain}.{service}", details, False, person, reason)
            return False, reason

        if self.is_sensitive(domain, service):
            if person == "Guest":
                reason = "Sensitive actions need a recognised face"
                self.log(f"{domain}.{service}", details, False, person, reason)
                return False, reason
            if self.identity_refresher is not None:
                # Re-check WHO is in front of the camera right now, not who it was
                # at the start of the session.
                try:
                    current = self.identity_refresher()
                except Exception as exc:  # noqa: BLE001
                    current = "Guest"
                    log.warning("Identity re-check failed: %s", exc)
                if current != person:
                    reason = "Identity could not be re-verified for a sensitive action"
                    self.log(f"{domain}.{service}", details, False, person, reason)
                    return False, reason
            if not self.confirm(description, person):
                reason = "No spoken confirmation received"
                self.log(f"{domain}.{service}", details, False, person, reason)
                return False, reason

        self.log(f"{domain}.{service}", details, True, person, "")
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
        self.audit.write(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "action": action,
                "person": person,
                "allowed": bool(allowed),
                "reason": reason,
                "details": details,
            }
        )
