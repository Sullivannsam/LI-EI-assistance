"""Backup vault for Li Ei's destructive file actions.

Nothing is deleted until a renamed copy is safely stored here. Every backup
gets a short number so it can be spoken ("restore backup two"), keeps the
original path in a manifest, and can be read or restored later.

All files stay inside the Li Ei project folder on the user's own machine.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any


class BackupStore:
    """Renamed copies of deleted files/directories with a small JSON index."""

    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self.dir = cfg.path(str(cfg.get("capabilities.backup_dir", "data/backups")))
        self.manifest = self.dir / "manifest.json"
        self.keep = max(1, int(cfg.get("capabilities.backups_keep", 50)))
        self.max_bytes = max(1, int(cfg.get("capabilities.backup_max_bytes", 100_000_000)))
        self._lock = threading.Lock()
        self.dir.mkdir(parents=True, exist_ok=True)
        self._items: list[dict[str, Any]] = self._load()

    # ---------- index ----------

    def _load(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self.manifest.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("items"), list):
                return [i for i in data["items"] if isinstance(i, dict)]
        except (OSError, json.JSONDecodeError):
            pass
        return []

    def _save(self) -> None:
        tmp = self.manifest.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"items": self._items}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(tmp, self.manifest)

    # ---------- creating backups ----------

    def backup(
        self, target: Path, root: Path, reason: str = "", allow_absolute: bool = False
    ) -> dict[str, Any] | None:
        """Copy ``target`` into the vault under a NEW name. Returns its record."""
        target = target.resolve()
        root = root.resolve()
        absolute = False
        try:
            original = str(target.relative_to(root))
        except ValueError:
            if not allow_absolute or not target.is_absolute():
                return None
            absolute = True
            original = str(target)
        if target == root or not target.exists():
            return None
        try:
            files = [target] if target.is_file() else list(target.rglob("*"))
            if sum(p.stat().st_size for p in files if p.is_file()) > self.max_bytes:
                return None  # never fill the disk trying to protect a huge folder
        except OSError:
            return None

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", target.name)[:60].strip("._") or "item"
        with self._lock:
            numbers = [int(i["id"]) for i in self._items if str(i.get("id", "")).isdigit()]
            ident = str(max(numbers, default=0) + 1)
            stored_name = f"{ident.zfill(3)}-{safe}-{stamp}"
            stored = self.dir / stored_name
            try:
                if target.is_dir():
                    shutil.copytree(target, stored)
                    kind = "directory"
                else:
                    shutil.copy2(target, stored)
                    kind = "file"
            except OSError:
                return None
            item = {
                "id": ident,
                "name": target.name,
                "original": original,
                "stored": stored_name,
                "kind": kind,
                "ts": time.time(),
                "when": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "absolute": absolute,
                "reason": str(reason)[:200],
            }
            self._items.append(item)
            while len(self._items) > self.keep:
                old = self._items.pop(0)
                old_path = self.dir / str(old.get("stored", ""))
                try:
                    if old_path.is_dir():
                        shutil.rmtree(old_path)
                    elif old_path.exists():
                        old_path.unlink()
                except OSError:
                    pass
            try:
                self._save()
            except OSError:
                return None
            return dict(item)

    # ---------- finding backups ----------

    def find(self, identifier: str) -> dict[str, Any] | None:
        key = str(identifier or "").strip().lower().strip(".#")
        key = re.sub(r"^(?:backup|number|item)\s+", "", key)
        if not key:
            return None
        for item in self._items:
            fields = (str(item.get("id", "")), str(item.get("name", "")),
                      str(item.get("original", "")), str(item.get("stored", "")))
            if any(key == field.lower() or key == field.lower().rstrip(".#") for field in fields):
                return dict(item)
        return None

    def list(self, limit: int = 20) -> list[dict[str, Any]]:
        """Short, spoken-friendly descriptions of what can be restored."""
        return [
            {
                "id": str(i.get("id", "")),
                "name": str(i.get("name", "")),
                "original": str(i.get("original", "")),
                "when": str(i.get("when", "")),
                "kind": str(i.get("kind", "file")),
            }
            for i in self._items[::-1][: max(1, limit)]
        ]

    def count(self) -> int:
        return len(self._items)

    # ---------- reading / restoring ----------

    def read(self, identifier: str, limit: int = 40000) -> dict[str, Any]:
        item = self.find(identifier)
        if not item:
            return {"ok": False, "error": "No backup matches that name or number."}
        stored = self.dir / str(item.get("stored", ""))
        try:
            if stored.is_dir():
                names = sorted(p.name for p in stored.iterdir())
                return {"ok": True, "id": item["id"], "name": item["name"],
                        "listing": names[:200], "content": ""}
            data = stored.read_bytes()[: max(1, limit)]
            return {"ok": True, "id": item["id"], "name": item["name"],
                    "content": data.decode("utf-8", "replace")}
        except OSError as exc:
            return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}

    def restore(self, identifier: str, root: Path) -> dict[str, Any]:
        """Put a backup back at its original path; never overwrite blindly."""
        item = self.find(identifier)
        if not item:
            return {"ok": False, "error": "No backup matches that name or number."}
        root = root.resolve()
        raw = str(item.get("original", ""))
        origin = Path(raw).resolve() if item.get("absolute") else (root / raw).resolve()
        if origin == root or (not item.get("absolute") and root not in origin.parents):
            return {"ok": False, "error": "That backup's original path is outside the project."}
        stored = self.dir / str(item.get("stored", ""))
        if not stored.exists():
            return {"ok": False, "error": "That backup file is missing."}
        try:
            if origin.exists():
                # Keep the current version too, in case the restore was a mistake.
                self.backup(origin, root, reason="replaced during restore")
            origin.parent.mkdir(parents=True, exist_ok=True)
            if stored.is_dir():
                if origin.exists():
                    shutil.rmtree(origin)
                shutil.copytree(stored, origin)
            else:
                shutil.copy2(stored, origin)
        except OSError as exc:
            return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}
        return {
            "ok": True,
            "id": str(item.get("id", "")),
            "name": str(item.get("name", "")),
            "path": str(origin) if item.get("absolute") else str(origin.relative_to(root)),
        }
