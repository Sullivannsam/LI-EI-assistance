"""Heartbeat file so something outside the process can tell it is stuck.

The main loop calls ``progress()`` whenever it does something. A background
thread writes data/health.json every few seconds. ``scripts/healthcheck.py``
(used by Docker HEALTHCHECK and easy to wire into systemd) exits non-zero if
the file is stale or marked unhealthy.

Optionally (health.exit_on_stall: true) the process exits itself when the loop
has frozen, so a service manager restarts it.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config

log = logging.getLogger("li_ei_home.health")


class Heartbeat:
    def __init__(
        self,
        cfg: "Config",
        status_fn: Callable[[], dict[str, Any]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        exit_fn: Callable[[int], None] = os._exit,
    ) -> None:
        self.path: Path = cfg.path(str(cfg.get("health.file", "data/health.json")))
        self.interval = float(cfg.get("health.interval_seconds", 5))
        self.idle_stall = float(cfg.get("health.idle_stall_seconds", 45))
        self.busy_stall = float(cfg.get("health.busy_stall_seconds", 240))
        self.exit_on_stall = bool(cfg.get("health.exit_on_stall", False))
        self._status_fn = status_fn
        self._clock = clock
        self._exit = exit_fn
        self._last_progress = clock()
        self.state = "starting"
        self.suspend_stall_check = False  # True while deliberately waiting (push-to-talk)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def progress(self, state: str | None = None) -> None:
        if state:
            self.state = state
        self._last_progress = self._clock()

    def stalled_for(self) -> float:
        return self._clock() - self._last_progress

    @property
    def healthy(self) -> bool:
        if self.suspend_stall_check:
            return True
        limit = self.busy_stall if self.state in {"thinking", "speaking", "starting"} else self.idle_stall
        return self.stalled_for() < limit

    def snapshot(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "timestamp": time.time(),
            "state": self.state,
            "healthy": self.healthy,
            "stalled_seconds": round(self.stalled_for(), 1),
            "pid": os.getpid(),
        }
        if self._status_fn:
            try:
                data.update(self._status_fn())
            except Exception as exc:  # noqa: BLE001
                data["status_error"] = str(exc)
        return data

    def write(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.snapshot()), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError as exc:
            log.debug("Heartbeat write failed: %s", exc)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.write()
            if self.exit_on_stall and not self.healthy:
                log.critical("Main loop stalled for %.0fs - exiting so the service manager restarts me",
                             self.stalled_for())
                self._exit(3)
                return

    def start(self) -> None:
        self.write()
        self._thread = threading.Thread(target=self._run, name="heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self.path.unlink()
        except OSError:
            pass


def check_health_file(path: Path, max_age: float = 60.0) -> tuple[bool, str]:
    """Used by scripts/healthcheck.py. Returns (ok, message)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, "no health file (assistant not running?)"
    age = time.time() - float(data.get("timestamp", 0))
    if age > max_age:
        return False, f"heartbeat is {age:.0f}s old"
    if not data.get("healthy", False):
        return False, f"unhealthy: state={data.get('state')} stalled {data.get('stalled_seconds')}s"
    return True, f"ok (state={data.get('state')})"
