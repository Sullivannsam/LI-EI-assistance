import threading
import time
import types

import pytest

from modules.identity import IdentityService


class FakeFace:
    available = True
    def __init__(self, names): self.names, self.calls = list(names), 0
    def identify_from_camera(self):
        self.calls += 1
        n = self.names.pop(0)
        if isinstance(n, Exception):
            raise n
        return types.SimpleNamespace(name=n, score=0.7, note="")


def svc(face, cfg, clock):
    return IdentityService(face, cfg, clock=clock)


def test_cached_between_turns_and_refreshed_after_ttl(make_cfg):
    now = [0.0]
    f = FakeFace(["samm", "samm", "Guest"])
    s = svc(f, make_cfg({"face.reidentify_seconds": 90}), lambda: now[0])
    assert s.current(force=True) == "samm"
    now[0] = 30
    assert s.current() == "samm" and f.calls == 1          # no camera access per sentence
    now[0] = 100
    assert s.current() == "samm" and f.calls == 2          # re-check after TTL
    assert s.current(force=True) == "Guest" and f.calls == 3


def test_guest_is_rechecked_sooner(make_cfg):
    now = [0.0]
    f = FakeFace(["Guest", "ann"])
    s = svc(f, make_cfg({"face.guest_recheck_seconds": 20}), lambda: now[0])
    assert s.current() == "Guest"
    now[0] = 25
    assert s.current() == "ann"


def test_camera_errors_fail_closed_to_guest_and_retry_soon(make_cfg):
    now = [0.0]
    f = FakeFace([RuntimeError("no camera"), "samm"])
    s = svc(f, make_cfg(), lambda: now[0])
    assert s.current() == "Guest"
    now[0] = 6
    assert s.current() == "samm"


def test_hanging_camera_times_out(make_cfg):
    release = threading.Event()
    class Hang:
        available = True
        def identify_from_camera(self):
            release.wait(5)
            return types.SimpleNamespace(name="samm", score=1, note="")
    s = IdentityService(Hang(), make_cfg({"face.lookup_timeout_seconds": 0.2}))
    t0 = time.monotonic()
    assert s.current(force=True) == "Guest"
    assert time.monotonic() - t0 < 1.5
    assert s.current(force=True) == "Guest"          # previous lookup still pending: stays safe, no pile-up
    release.set()


def test_disabled_face_is_guest(make_cfg):
    class Off:
        available = False
    assert IdentityService(Off(), make_cfg()).current(force=True) == "Guest"
    assert IdentityService(None, make_cfg()).current() == "Guest"
