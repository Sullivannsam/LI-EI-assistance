"""Who is in front of the camera? Cached, time-limited, never blocks the assistant.

The old code opened the webcam for every single sentence (slow, and the first
frames are dark). Now identity is looked up once when a session starts, then
re-checked every ``reidentify_seconds`` (sooner for unknown people, so a
family member who walks into view is recognised quickly) and always before a
sensitive action. The lookup runs in a worker thread with a timeout: a webcam
that hangs while opening must not freeze the voice loop.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config

log = logging.getLogger("li_ei_home.identity")


class IdentityService:
    def __init__(
        self,
        face: Any,
        cfg: "Config",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.face = face
        self._clock = clock
        self.known_ttl = float(cfg.get("face.reidentify_seconds", 90))
        self.guest_ttl = float(cfg.get("face.guest_recheck_seconds", 20))
        self.timeout = float(cfg.get("face.lookup_timeout_seconds", 5))
        self.person = "Guest"
        self.last_note = ""
        self._ts = float("-inf")
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="face")
        self._pending = None

    @property
    def enabled(self) -> bool:
        return bool(self.face is not None and getattr(self.face, "available", False))

    def reset(self) -> None:
        """Forget the cached identity (call when a new session starts)."""
        self.person = "Guest"
        self._ts = float("-inf")

    def current(self, force: bool = False) -> str:
        if not self.enabled:
            return "Guest"
        ttl = self.known_ttl if self.person != "Guest" else self.guest_ttl
        if not force and self._clock() - self._ts < ttl:
            return self.person
        return self._refresh()

    def _refresh(self) -> str:
        if self._pending is not None and not self._pending.done():
            return "Guest"  # camera still busy from a previous attempt: stay safe
        future = self._pool.submit(self.face.identify_from_camera)
        self._pending = future
        try:
            match = future.result(timeout=self.timeout)
        except FutureTimeout:
            log.warning("Camera lookup timed out after %.0fs; treating as Guest", self.timeout)
            self._set("Guest", retry_soon=True)
        except Exception as exc:  # noqa: BLE001 - camera missing, model not installed...
            log.warning("Face recognition skipped: %s", exc)
            self._set("Guest", retry_soon=True)
        else:
            self.last_note = getattr(match, "note", "")
            if match.name != "Guest":
                log.info("Identified speaker: %s (score %.2f)", match.name, match.score)
            self._set(match.name)
        return self.person

    def _set(self, person: str, retry_soon: bool = False) -> None:
        self.person = person
        # after a failure, look again in ~5 s instead of waiting a full interval
        self._ts = self._clock() - (self.guest_ttl - 5 if retry_soon else 0)
