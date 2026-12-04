"""Local face recognition with an encrypted on-disk vault.

Embeddings are computed by InsightFace (ONNX, local). Only encrypted bytes
are written to disk. No face data leaves the machine.

What changed for stability / security
-------------------------------------
* The encryption key is no longer left next to the vault. Order of preference:
    1. FACE_VAULT_KEY environment variable
    2. the operating-system keyring (Windows Credential Manager, macOS
       Keychain, Secret Service on Linux) - an old key file is migrated in
    3. data/faces/secret.key (0600) as a last resort, with a warning
* The vault is written atomically (temp file + rename) and a .bak is kept, so
  a crash or power cut cannot leave a half-written file.
* A vault that cannot be decrypted disables face recognition (assistant keeps
  working as Guest) instead of crashing - and is never overwritten.
* Recognition votes over several frames, needs a decent detection score and
  face size, and refuses to pick between two near-identical matches.
* Identity is by embedding only - there is NO liveness check. A printed photo
  or phone video can fool any camera-only face recognition, which is why
  sensitive actions additionally need a spoken confirmation (see security.py).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
from cryptography.fernet import Fernet, InvalidToken

if TYPE_CHECKING:
    from .config import Config

log = logging.getLogger("li_ei_home.face")

KEYRING_SERVICE = "li-ei-home"
KEYRING_USER = "face-vault-key"
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 _-]{0,39}$")


class FaceUnavailable(RuntimeError):
    pass


@dataclass
class FaceMatch:
    name: str            # enrolled name or "Guest"
    score: float = 0.0   # cosine similarity of the accepted match (0 for Guest)
    face_found: bool = False
    note: str = ""       # why it fell back to Guest (useful for calibration)

    @property
    def is_guest(self) -> bool:
        return self.name == "Guest"


# ---------- camera ----------


def capture_frames(
    camera_index: int = 0, count: int = 3, warmup: int = 4, interval: float = 0.12
) -> list[np.ndarray]:
    """Grab a few BGR frames. The first frames of a webcam are dark/blurry while
    auto-exposure settles, so a few are thrown away first."""
    import cv2

    cap = cv2.VideoCapture(camera_index)
    try:
        if not cap.isOpened():
            raise FaceUnavailable(f"Camera {camera_index} could not be opened")
        for _ in range(max(0, warmup)):
            cap.read()
        frames: list[np.ndarray] = []
        for _ in range(count):
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
            time.sleep(interval)
        if not frames:
            raise FaceUnavailable("Camera did not return a frame")
        return frames
    finally:
        cap.release()


def capture_frame(camera_index: int = 0) -> np.ndarray:
    """Grab one BGR frame from the webcam (kept for scripts)."""
    return capture_frames(camera_index, count=1)[0]


# ---------- key management ----------


def _keyring_module():
    try:
        import keyring  # type: ignore

        return keyring
    except Exception:  # noqa: BLE001 - optional dependency / no backend
        return None


def _write_private(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(str(path), flags, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    try:
        path.chmod(0o600)
    except OSError:
        pass


def load_or_create_key(key_path: Path, env_value: str = "") -> tuple[bytes, str]:
    """Return (key, source) where source is 'env', 'keyring' or 'file'."""
    if env_value:
        key = env_value.encode()
        try:
            Fernet(key)
        except Exception as exc:  # noqa: BLE001
            raise FaceUnavailable("FACE_VAULT_KEY is not a valid Fernet key") from exc
        return key, "env"

    kr = _keyring_module()
    stored: str | None = None
    if kr is not None:
        try:
            stored = kr.get_password(KEYRING_SERVICE, KEYRING_USER)
        except Exception as exc:  # noqa: BLE001 - headless Linux has no backend
            log.debug("Keyring unavailable: %s", exc)
            kr = None
    if stored:
        return stored.encode(), "keyring"

    if key_path.exists():
        key = key_path.read_bytes().strip()
        if kr is not None:
            try:  # migrate: store, verify, only then remove the file
                kr.set_password(KEYRING_SERVICE, KEYRING_USER, key.decode())
                if kr.get_password(KEYRING_SERVICE, KEYRING_USER) == key.decode():
                    key_path.unlink()
                    log.info("Face-vault key moved from %s into the OS keyring", key_path)
                    return key, "keyring"
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not migrate key to keyring: %s", exc)
        log.warning(
            "Face-vault key is stored in %s next to the vault. Anyone who can copy "
            "data/faces gets both. Install 'keyring' or set FACE_VAULT_KEY.", key_path,
        )
        return key, "file"

    key = Fernet.generate_key()
    if kr is not None:
        try:
            kr.set_password(KEYRING_SERVICE, KEYRING_USER, key.decode())
            if kr.get_password(KEYRING_SERVICE, KEYRING_USER) == key.decode():
                return key, "keyring"
        except Exception as exc:  # noqa: BLE001
            log.debug("Could not store new key in keyring: %s", exc)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    _write_private(key_path, key)
    log.warning("New face-vault key saved to %s (no OS keyring available)", key_path)
    return key, "file"


# ---------- vault ----------


class FaceVault:
    def __init__(self, cfg: "Config") -> None:
        self.cfg = cfg
        self.enabled = bool(cfg.get("face.enabled", True))
        self.camera_index = int(cfg.get("face.camera_index", 0))
        self.threshold = float(cfg.get("face.similarity_threshold", 0.42))
        self.margin = float(cfg.get("face.min_margin", 0.04))
        self.min_det_score = float(cfg.get("face.min_detection_score", 0.6))
        self.min_face_px = int(cfg.get("face.min_face_pixels", 60))
        self.verify_frames = max(1, int(cfg.get("face.verify_frames", 3)))
        self.verify_votes = max(1, min(self.verify_frames, int(cfg.get("face.verify_votes", 2))))
        self.det_size = int(cfg.get("face.det_size", 480))
        self.dir: Path = cfg.path("data/faces")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.key_path = self.dir / "secret.key"
        self.store_path = self.dir / "faces.enc"
        self.people: dict[str, dict[str, Any]] = {}
        self.load_error = ""
        self.key_source = ""
        self._app = None
        try:
            key, self.key_source = load_or_create_key(
                self.key_path, os.getenv("FACE_VAULT_KEY", "")
            )
            self.cipher = Fernet(key)
            self.people = self._load()
        except (FaceUnavailable, InvalidToken, ValueError) as exc:
            self.load_error = str(exc) or exc.__class__.__name__
            self.cipher = None  # type: ignore[assignment]
            log.error("Face recognition disabled: %s", self.load_error)

    @property
    def available(self) -> bool:
        return self.enabled and not self.load_error

    # ---------- encrypted storage ----------

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.store_path.exists():
            return {}
        try:
            plain = self.cipher.decrypt(self.store_path.read_bytes())
            data = json.loads(plain.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - wrong key / corrupt file
            raise FaceUnavailable(
                f"Could not decrypt {self.store_path.name} ({exc.__class__.__name__}). "
                "Wrong key or damaged file. It has NOT been modified; restore the key "
                "or the faces.enc.bak copy."
            ) from exc
        return data if isinstance(data, dict) else {}

    def _save(self) -> None:
        if self.load_error:
            raise FaceUnavailable(f"Refusing to overwrite an unreadable vault: {self.load_error}")
        token = self.cipher.encrypt(json.dumps(self.people).encode("utf-8"))
        tmp = self.store_path.with_suffix(".enc.tmp")
        _write_private(tmp, token)
        if self.store_path.exists():
            try:
                _write_private(self.store_path.with_suffix(".enc.bak"), self.store_path.read_bytes())
            except OSError:
                pass
        os.replace(tmp, self.store_path)

    # ---------- InsightFace ----------

    def _analysis(self):
        if self._app is None:
            try:
                from insightface.app import FaceAnalysis
            except ImportError as exc:  # pragma: no cover - depends on install
                raise FaceUnavailable(
                    "insightface is not installed. Run: pip install insightface onnxruntime"
                ) from exc
            app = FaceAnalysis(
                name=str(self.cfg.get("face.model", "buffalo_l")),
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=-1, det_size=(self.det_size, self.det_size))
            self._app = app
        return self._app

    def preload(self) -> None:
        """Load the model at startup (it takes seconds) instead of on the first sentence."""
        if self.available:
            try:
                self._analysis()
            except Exception as exc:  # noqa: BLE001
                log.warning("Face model preload skipped: %s", exc)

    @staticmethod
    def _normalize(vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector

    def _best_face(self, frame: np.ndarray) -> tuple[np.ndarray, float] | None:
        """(normalized embedding, detection score) of the largest usable face."""
        faces = self._analysis().get(frame)
        usable = []
        for face in faces or []:
            box = np.asarray(face.bbox, dtype=np.float32)
            width = float(box[2] - box[0])
            det = float(getattr(face, "det_score", 1.0))
            if width >= self.min_face_px and det >= self.min_det_score:
                usable.append((width * float(box[3] - box[1]), face, det))
        if not usable:
            return None
        _, face, det = max(usable, key=lambda item: item[0])
        return self._normalize(np.asarray(face.embedding, dtype=np.float32)), det

    def embedding(self, frame: np.ndarray) -> np.ndarray | None:
        best = self._best_face(frame)
        return best[0] if best else None

    # ---------- enrollment ----------

    def enroll(self, name: str, frames: list[np.ndarray]) -> int:
        """Enroll a person from several frames; returns number of samples used."""
        name = name.strip()
        if not NAME_RE.match(name) or name.lower() == "guest":
            raise ValueError(
                "Name must start with a letter, use only letters/digits/space/-/_ "
                "(max 40 characters) and cannot be 'Guest'."
            )
        vectors = [v for v in (self.embedding(f) for f in frames) if v is not None]
        if len(vectors) < 3:
            raise FaceUnavailable(
                f"Only {len(vectors)} usable face(s) found. Face the camera in good light, "
                "closer than 1.5 m, and try again."
            )
        centroid = self._normalize(np.mean(np.stack(vectors), axis=0))
        kept = [v for v in vectors if float(np.dot(v, centroid)) >= 0.5]  # drop outliers
        if len(kept) < 3:
            raise FaceUnavailable(
                "The captured faces were too inconsistent (different people or heavy blur)."
            )
        average = self._normalize(np.mean(np.stack(kept), axis=0))
        self.people[name] = {
            "embedding": [float(x) for x in average],
            "samples": len(kept),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self._save()
        return len(kept)

    # ---------- recognition ----------

    def _match_vector(self, vector: np.ndarray) -> FaceMatch:
        scores = sorted(
            (
                (float(np.dot(vector, self._normalize(np.asarray(rec["embedding"], dtype=np.float32)))), name)
                for name, rec in self.people.items()
            ),
            reverse=True,
        )
        best, best_name = scores[0]
        if best < self.threshold:
            return FaceMatch("Guest", best, True, f"best score {best:.2f} below {self.threshold:.2f}")
        if len(scores) > 1 and best - scores[1][0] < self.margin:
            return FaceMatch("Guest", best, True, "ambiguous between two enrolled people")
        return FaceMatch(best_name, best, True)

    def recognize(self, frame: np.ndarray) -> FaceMatch:
        """Identify from a single frame."""
        if not self.people:
            return FaceMatch("Guest", note="nobody enrolled")
        vector = self.embedding(frame)
        if vector is None:
            return FaceMatch("Guest", note="no usable face in frame")
        return self._match_vector(vector)

    def recognize_frames(self, frames: list[np.ndarray]) -> FaceMatch:
        """Identify by voting across frames: the same person must win in
        ``verify_votes`` of them, which filters one-off mismatches."""
        if not self.people:
            return FaceMatch("Guest", note="nobody enrolled")
        results = [self.recognize(f) for f in frames]
        found = [r for r in results if r.face_found]
        if not found:
            return FaceMatch("Guest", note="no usable face in frame")
        tally: dict[str, list[float]] = {}
        for r in found:
            if not r.is_guest:
                tally.setdefault(r.name, []).append(r.score)
        if tally:
            name, scores = max(tally.items(), key=lambda kv: (len(kv[1]), sum(kv[1])))
            needed = min(self.verify_votes, max(1, len(frames)))
            if len(scores) >= needed:
                return FaceMatch(name, sum(scores) / len(scores), True)
        return FaceMatch("Guest", max((r.score for r in found), default=0.0), True,
                         found[0].note or "not enough agreeing frames")

    def identify_from_camera(self) -> FaceMatch:
        frames = capture_frames(self.camera_index, count=self.verify_frames)
        return self.recognize_frames(frames)

    def list_people(self) -> list[str]:
        return sorted(self.people)

    def delete(self, name: str) -> bool:
        if name not in self.people:
            return False
        del self.people[name]
        self._save()
        return True

    def scores(self, frame: np.ndarray) -> dict[str, float]:
        """Similarity to every enrolled person (used by scripts/test_face.py to
        pick a threshold that suits your camera and lighting)."""
        vector = self.embedding(frame)
        if vector is None:
            return {}
        return {
            name: float(np.dot(vector, self._normalize(np.asarray(rec["embedding"], dtype=np.float32))))
            for name, rec in self.people.items()
        }
