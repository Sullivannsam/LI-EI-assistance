import os
import sys
import types

import numpy as np
import pytest

from modules import face as face_mod
from modules.face import FaceUnavailable, FaceVault, load_or_create_key


def vec(seed, noise=0.0, base=None):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=512) if base is None else base + rng.normal(size=512) * noise
    return v / np.linalg.norm(v)


class StubVault(FaceVault):
    """FaceVault whose 'frames' are already embeddings (no insightface needed)."""
    def _best_face(self, frame):
        return (frame, 0.9) if frame is not None else None


@pytest.fixture(autouse=True)
def no_keyring(monkeypatch):
    monkeypatch.setattr(face_mod, "_keyring_module", lambda: None)
    monkeypatch.delenv("FACE_VAULT_KEY", raising=False)


def test_enroll_recognize_roundtrip_and_persistence(make_cfg):
    cfg = make_cfg()
    v = StubVault(cfg)
    sam, ann = vec(1), vec(2)
    assert v.enroll("samm", [vec(1, 0.05, sam) for _ in range(6)]) == 6
    v.enroll("ann", [vec(2, 0.05, ann) for _ in range(6)])
    assert v.recognize(vec(10, 0.05, sam)).name == "samm"
    assert v.recognize(vec(11, 0.05, ann)).name == "ann"
    stranger = v.recognize(vec(99))
    assert stranger.is_guest and "below" in stranger.note
    v2 = StubVault(cfg)                       # reload from disk, decrypts fine
    assert v2.list_people() == ["ann", "samm"]


def test_voting_rejects_single_lucky_frame(make_cfg):
    v = StubVault(make_cfg({"face.verify_votes": 2}))
    sam = vec(1)
    v.enroll("samm", [vec(1, 0.05, sam) for _ in range(5)])
    frames = [vec(10, 0.05, sam), vec(50), vec(51)]
    assert v.recognize_frames(frames).is_guest
    assert v.recognize_frames([vec(10, 0.05, sam), vec(12, 0.05, sam), vec(52)]).name == "samm"


def test_ambiguous_twins_become_guest(make_cfg):
    v = StubVault(make_cfg())
    base = vec(3)
    v.enroll("a", [vec(4, 0.02, base) for _ in range(5)])
    v.enroll("b", [vec(5, 0.02, base) for _ in range(5)])
    r = v.recognize(vec(6, 0.02, base))
    assert r.is_guest and "ambiguous" in r.note


def test_name_validation(make_cfg):
    v = StubVault(make_cfg())
    for bad in ["", "Guest", "guest", "a.b", "x" * 50, "1abc", "../../x"]:
        with pytest.raises(ValueError):
            v.enroll(bad, [vec(1)] * 5)


def test_enroll_needs_enough_consistent_faces(make_cfg):
    v = StubVault(make_cfg())
    with pytest.raises(FaceUnavailable):
        v.enroll("samm", [vec(1), None, None])
    with pytest.raises(FaceUnavailable, match="inconsistent"):
        v.enroll("samm", [vec(i) for i in range(10, 16)])  # six different people


def test_corrupt_vault_disables_but_is_not_overwritten(make_cfg):
    cfg = make_cfg()
    v = StubVault(cfg)
    v.enroll("samm", [vec(1, 0.05, vec(1)) for _ in range(5)])
    original = v.store_path.read_bytes()
    v.key_path.write_bytes(__import__("cryptography.fernet", fromlist=["Fernet"]).Fernet.generate_key())  # wrong key
    broken = StubVault(cfg)
    assert not broken.available and broken.load_error
    with pytest.raises(FaceUnavailable):
        broken.enroll("x", [vec(1)] * 5)
    assert v.store_path.read_bytes() == original


def test_atomic_save_leaves_backup(make_cfg):
    v = StubVault(make_cfg())
    v.enroll("samm", [vec(1, 0.05, vec(1)) for _ in range(5)])
    v.enroll("ann", [vec(2, 0.05, vec(2)) for _ in range(5)])
    assert v.store_path.with_suffix(".enc.bak").exists()
    assert not v.store_path.with_suffix(".enc.tmp").exists()
    if os.name == "posix":
        assert oct(v.store_path.stat().st_mode)[-3:] == "600"


def test_key_from_env_wins(tmp_path, monkeypatch):
    from cryptography.fernet import Fernet
    k = Fernet.generate_key().decode()
    key, src = load_or_create_key(tmp_path / "secret.key", k)
    assert src == "env" and key == k.encode() and not (tmp_path / "secret.key").exists()
    with pytest.raises(FaceUnavailable):
        load_or_create_key(tmp_path / "secret.key", "not-a-key")


def test_key_migrates_from_file_into_keyring(tmp_path, monkeypatch):
    store = {}
    fake = types.SimpleNamespace(
        get_password=lambda s, u: store.get((s, u)),
        set_password=lambda s, u, p: store.__setitem__((s, u), p),
    )
    monkeypatch.setattr(face_mod, "_keyring_module", lambda: fake)
    from cryptography.fernet import Fernet
    old = Fernet.generate_key()
    path = tmp_path / "secret.key"
    path.write_bytes(old)
    key, src = load_or_create_key(path, "")
    assert src == "keyring" and key == old and not path.exists()
    assert load_or_create_key(path, "")[1] == "keyring"        # next start reads it from the keyring


def test_new_key_goes_to_file_when_keyring_fails(tmp_path, monkeypatch):
    def boom(*a): raise RuntimeError("no backend")
    monkeypatch.setattr(face_mod, "_keyring_module", lambda: types.SimpleNamespace(get_password=boom, set_password=boom))
    key, src = load_or_create_key(tmp_path / "secret.key", "")
    assert src == "file" and (tmp_path / "secret.key").read_bytes() == key
