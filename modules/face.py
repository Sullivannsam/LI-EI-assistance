"""Local face recognition with an encrypted on-disk vault.

Embeddings are computed by InsightFace (ONNX, local). Only encrypted bytes
are written to disk. No face data leaves the machine.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
from cryptography.fernet import Fernet

if TYPE_CHECKING:
    from .config import Config


class FaceUnavailable(RuntimeError):
    pass


def capture_frame(camera_index: int = 0) -> np.ndarray:
    """Grab one BGR frame from the webcam."""
    import cv2

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise FaceUnavailable(f"Camera {camera_index} could not be opened")
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise FaceUnavailable("Camera did not return a frame")
    return frame


class FaceVault:
    def __init__(self, cfg: "Config") -> None:
        self.cfg = cfg
        self.enabled = bool(cfg.get("face.enabled", True))
        self.camera_index = int(cfg.get("face.camera_index", 0))
        self.threshold = float(cfg.get("face.similarity_threshold", 0.35))
        self.dir: Path = cfg.path("data/faces")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.key_path = self.dir / "secret.key"
        self.store_path = self.dir / "faces.enc"
        if not self.key_path.exists():
            self.key_path.write_bytes(Fernet.generate_key())
        self.key_path.chmod(0o600)
        self.cipher = Fernet(self.key_path.read_bytes())
        self.people: dict[str, dict[str, Any]] = self._load()
        self._app = None

    # ---------- encrypted storage ----------

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.store_path.exists():
            return {}
        try:
            plain = self.cipher.decrypt(self.store_path.read_bytes())
            data = json.loads(plain.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as exc:  # noqa: BLE001 - corrupt vault must not crash app
            raise FaceUnavailable(f"Could not decrypt face vault: {exc}") from exc

    def _save(self) -> None:
        plain = json.dumps(self.people).encode("utf-8")
        token = self.cipher.encrypt(plain)
        self.store_path.write_bytes(token)
        self.store_path.chmod(0o600)

    # ---------- InsightFace ----------

    def _analysis(self):
        if self._app is None:
            try:
                from insightface.app import FaceAnalysis
            except ImportError as exc:  # pragma: no cover - depends on install
                raise FaceUnavailable(
                    "insightface is not installed. Run: pip install insightface onnxruntime"
                ) from exc
            self._app = FaceAnalysis(
                name="buffalo_l", providers=["CPUExecutionProvider"]
            )
            self._app.prepare(ctx_id=-1, det_size=(640, 640))
        return self._app

    @staticmethod
    def _normalize(vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector

    def embedding(self, frame: np.ndarray) -> np.ndarray | None:
        """Return a normalized embedding for the largest face, or None."""
        faces = self._analysis().get(frame)
        if not faces:
            return None
        face = max(faces, key=lambda f: float(np.prod(np.asarray(f.bbox)[2:4])))
        return self._normalize(np.asarray(face.embedding, dtype=np.float32))

    # ---------- enrollment / recognition ----------

    def enroll(self, name: str, frames: list[np.ndarray]) -> int:
        """Enroll a person from several frames; returns number of samples used."""
        name = name.strip()
        if not name:
            raise ValueError("Name cannot be empty")
        vectors = [self.embedding(frame) for frame in frames]
        vectors = [v for v in vectors if v is not None]
        if not vectors:
            raise FaceUnavailable("No face found in the captured images")
        average = self._normalize(np.mean(np.stack(vectors), axis=0))
        permissions = dict(
            self.cfg.get(
                f"permissions.{name}",
                self.cfg.get("permissions.owner", {"allow_domains": [], "deny_services": []}),
            )
        )
        self.people[name] = {
            "embedding": [float(x) for x in average],
            "permissions": permissions,
        }
        self._save()
        return len(vectors)

    def recognize(self, frame: np.ndarray) -> tuple[str, dict[str, Any]]:
        """Return (name or 'Guest', effective permissions)."""
        if not self.people:
            return "Guest", dict(
                self.cfg.get(
                    "permissions.default_guest",
                    {"allow_domains": [], "deny_services": ["*"]},
                )
            )
        vector = self.embedding(frame)
        if vector is None:
            return "Guest", dict(
                self.cfg.get(
                    "permissions.default_guest",
                    {"allow_domains": [], "deny_services": ["*"]},
                )
            )
        best_name, best_score = "Guest", -1.0
        for name, record in self.people.items():
            stored = self._normalize(np.asarray(record["embedding"], dtype=np.float32))
            score = float(np.dot(vector, stored))
            if score > best_score:
                best_name, best_score = name, score
        if best_score < self.threshold:
            return "Guest", dict(
                self.cfg.get(
                    "permissions.default_guest",
                    {"allow_domains": [], "deny_services": ["*"]},
                )
            )
        return best_name, dict(self.people[best_name].get("permissions", {}))

    def recognize_from_camera(self) -> tuple[str, dict[str, Any]]:
        return self.recognize(capture_frame(self.camera_index))

    def list_people(self) -> list[str]:
        return sorted(self.people)

    def delete(self, name: str) -> bool:
        if name not in self.people:
            return False
        del self.people[name]
        self._save()
        return True
