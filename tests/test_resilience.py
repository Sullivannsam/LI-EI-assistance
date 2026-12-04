import pytest

from modules.resilience import CircuitBreaker, CircuitOpen, retry


def test_breaker_opens_then_half_opens():
    now = [0.0]
    cb = CircuitBreaker("x", failure_threshold=2, reset_seconds=10, clock=lambda: now[0])

    def boom():
        raise ValueError("down")

    for _ in range(2):
        with pytest.raises(ValueError):
            cb.call(boom)
    with pytest.raises(CircuitOpen):
        cb.call(lambda: 1)
    now[0] = 11.0
    assert cb.call(lambda: 42) == 42  # trial call succeeds, circuit closes
    assert not cb.is_open


def test_retry_backoff_and_giveup():
    calls, sleeps = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("net")
        return "ok"

    assert retry(flaky, attempts=3, base_delay=1, sleep=sleeps.append) == "ok"
    assert sleeps == [1, 2]
    with pytest.raises(OSError):
        retry(lambda: (_ for _ in ()).throw(OSError("x")), attempts=2, sleep=lambda s: None)


def test_retry_respects_should_retry():
    calls = []

    def bad():
        calls.append(1)
        raise ValueError("permanent")

    with pytest.raises(ValueError):
        retry(bad, attempts=5, should_retry=lambda e: False, sleep=lambda s: None)
    assert len(calls) == 1
