"""Small resilience helpers shared by every network-facing module.

* CircuitBreaker - after N consecutive failures stop calling a dead service
  for a cool-down period, so the assistant answers fast instead of waiting
  for a timeout on every single request.
* retry - call a function again with exponential backoff.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, TypeVar

T = TypeVar("T")


class CircuitOpen(RuntimeError):
    """Raised when a call is refused because the circuit is open."""


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        failure_threshold: int = 3,
        reset_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = max(1, int(failure_threshold))
        self.reset_seconds = float(reset_seconds)
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._is_open_locked()

    def _is_open_locked(self) -> bool:
        if self._opened_at is None:
            return False
        if self._clock() - self._opened_at >= self.reset_seconds:
            return False  # half-open: let one trial call through
        return True

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._opened_at = self._clock()

    def call(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        with self._lock:
            if self._is_open_locked():
                raise CircuitOpen(f"{self.name} is temporarily unavailable")
        try:
            result = fn(*args, **kwargs)
        except Exception:
            self.record_failure()
            raise
        self.record_success()
        return result


def retry(
    fn: Callable[[], T],
    attempts: int = 3,
    base_delay: float = 0.4,
    max_delay: float = 4.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    sleep: Callable[[float], None] = time.sleep,
    should_retry: Callable[[BaseException], bool] | None = None,
) -> T:
    """Run fn(); on failure wait base_delay * 2**n and try again."""
    last: BaseException | None = None
    for attempt in range(max(1, attempts)):
        try:
            return fn()
        except retry_on as exc:  # noqa: PERF203
            last = exc
            if should_retry is not None and not should_retry(exc):
                raise
            if attempt == attempts - 1:
                break
            sleep(min(max_delay, base_delay * (2**attempt)))
    assert last is not None
    raise last
