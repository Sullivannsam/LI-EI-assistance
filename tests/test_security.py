import json

import numpy as np

from modules.security import ActionGuard, AuditLog, parse_confirmation


YES = ["yes", "confirm", "go ahead"]
NO = ["no", "cancel", "stop"]


def test_confirmation_whole_words():
    assert parse_confirmation("Yes, go ahead.", YES, NO)
    assert not parse_confirmation("I don't know", YES, NO)        # 'no' inside 'know' must not matter
    assert not parse_confirmation("yes... no wait, cancel", YES, NO)  # any denial wins
    assert not parse_confirmation("yesterday was fun", YES, NO)   # 'yes' inside 'yesterday'
    assert not parse_confirmation("", YES, NO)
    assert parse_confirmation("GO AHEAD please", YES, NO)


def test_permission_tiers(make_cfg):
    g = ActionGuard(make_cfg())
    assert g.check_permission("Guest", "light", "turn_on")[0]
    assert not g.check_permission("Guest", "lock", "unlock")[0]
    assert g.check_permission("samm", "lock", "unlock")[0]              # listed owner
    ok, why = g.check_permission("friend", "lock", "unlock")            # enrolled but not owner
    assert not ok and "lock" in why
    assert g.check_permission("friend", "climate", "turn_on")[0]
    assert not g.check_permission("friend", "camera", "snapshot")[0]    # not in member domains


def test_empty_allow_list_denies_everything(make_cfg):
    cfg = make_cfg({"permissions.default_guest": {"allow_domains": [], "deny_services": []}})
    assert not ActionGuard(cfg).check_permission("Guest", "light", "turn_on")[0]


class FakeRec:
    def record_until_silence(self, **kw): return np.ones(1600, dtype=np.float32)


class FakeSTT:
    def __init__(self, text): self.text = text
    def transcribe(self, audio): return self.text


class FakeTTS:
    def __init__(self): self.said = []
    def speak(self, t): self.said.append(t)


def test_sensitive_needs_confirmation_and_logs(make_cfg):
    cfg = make_cfg()
    g = ActionGuard(cfg, FakeRec(), FakeSTT("yes please go ahead"), FakeTTS())
    assert g.authorize("samm", "lock", "unlock", "Unlock the front door", "lock.front")[0]
    g2 = ActionGuard(cfg, FakeRec(), FakeSTT("I know"), FakeTTS())
    ok, reason = g2.authorize("samm", "lock", "unlock", "Unlock the front door")
    assert not ok and "confirmation" in reason
    lines = [json.loads(l) for l in g.log_path.read_text().splitlines()]
    assert any(l["action"] == "confirmation" and l["person"] == "samm" for l in lines)
    assert all("person" in l for l in lines)


def test_no_audio_stack_fails_closed(make_cfg):
    g = ActionGuard(make_cfg())
    assert not g.authorize("samm", "lock", "unlock", "x")[0]


def test_identity_recheck_blocks_swapped_person(make_cfg):
    g = ActionGuard(make_cfg(), FakeRec(), FakeSTT("yes"), FakeTTS(), identity_refresher=lambda: "Guest")
    ok, reason = g.authorize("samm", "lock", "unlock", "x")
    assert not ok and "re-verified" in reason
    g = ActionGuard(make_cfg(), FakeRec(), FakeSTT("yes"), FakeTTS(), identity_refresher=lambda: "samm")
    assert g.authorize("samm", "lock", "unlock", "x")[0]


def test_guest_cannot_do_sensitive_even_if_allowed(make_cfg):
    cfg = make_cfg({"permissions.default_guest": {"allow_domains": ["*"], "deny_services": []}})
    g = ActionGuard(cfg, FakeRec(), FakeSTT("yes"), FakeTTS())
    assert not g.authorize("Guest", "lock", "unlock", "x")[0]


def test_rate_limit(make_cfg):
    now = [0.0]
    g = ActionGuard(make_cfg({"security.max_actions_per_minute": 3}), clock=lambda: now[0])
    assert all(g.authorize("samm", "light", "turn_on", "x")[0] for _ in range(3))
    ok, reason = g.authorize("samm", "light", "turn_on", "x")
    assert not ok and "Too many" in reason
    now[0] = 61
    assert g.authorize("samm", "light", "turn_on", "x")[0]


def test_audit_rotation(tmp_path):
    log = AuditLog(tmp_path / "a.log", max_bytes=200, backups=2)
    for i in range(40):
        log.write({"i": i, "pad": "x" * 30})
    names = sorted(p.name for p in tmp_path.iterdir())
    assert "a.log" in names and "a.log.1" in names and "a.log.3" not in names
