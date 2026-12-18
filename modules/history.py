"""Persistent conversation history for Li Ei.

Every exchange is written to a local SQLite database so Li Ei remembers past
chats across restarts. Nothing leaves the machine. The store is bounded and
thread-safe, and a corrupt/unwritable database never stops the assistant.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class HistoryStore:
    """Append-only conversation log with keyword search."""

    def __init__(self, cfg: Any) -> None:
        enabled = cfg.get("capabilities.history_enabled", True)
        self.enabled = bool(enabled)
        path = cfg.path(str(cfg.get("capabilities.history_file", "data/history/conversations.db")))
        self.path: Path = path
        self.limit = int(cfg.get("capabilities.history_limit", 2000))
        self._lock = threading.Lock()
        self._db: sqlite3.Connection | None = None
        if self.enabled:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._db = sqlite3.connect(str(path), check_same_thread=False)
                self._db.execute("PRAGMA journal_mode=WAL")
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS turns ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, "
                    "person TEXT NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL)"
                )
                self._db.commit()
            except Exception:  # noqa: BLE001 - history is best-effort
                self._db = None

    def _available(self) -> bool:
        return self.enabled and self._db is not None

    def add(self, person: str, user_text: str, reply: str) -> bool:
        """Record one exchange (two rows). Returns True when it was stored."""
        if not self._available() or (not str(user_text).strip() and not str(reply).strip()):
            return False
        try:
            with self._lock:
                assert self._db is not None
                now = time.time()
                who = str(person or "Guest")
                self._db.executemany(
                    "INSERT INTO turns (ts, person, role, text) VALUES (?, ?, ?, ?)",
                    [
                        (now, who, "user", str(user_text)[:8000]),
                        (now, who, "assistant", str(reply)[:8000]),
                    ],
                )
                self._db.commit()
                count = self._db.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
                if count > self.limit:
                    self._db.execute(
                        "DELETE FROM turns WHERE id IN (SELECT id FROM turns ORDER BY id LIMIT ?)",
                        (count - self.limit,),
                    )
                    self._db.commit()
            return True
        except Exception:  # noqa: BLE001
            return False

    def recent(self, n: int = 10) -> list[dict[str, Any]]:
        if not self._available():
            return []
        try:
            with self._lock:
                assert self._db is not None
                rows = self._db.execute(
                    "SELECT ts, person, role, text FROM turns ORDER BY id DESC LIMIT ?", (max(1, n),)
                ).fetchall()
            return [
                {"ts": r[0], "person": r[1], "role": r[2], "text": r[3]}
                for r in reversed(rows)
            ]
        except Exception:  # noqa: BLE001
            return []

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        if not self._available():
            return []
        words = [w for w in str(query).split() if w]
        if not words:
            return self.recent(limit)
        try:
            with self._lock:
                assert self._db is not None
                clauses = " AND ".join("LOWER(text) LIKE ?" for _ in words)
                params = [f"%{w.lower()}%" for w in words] + [max(1, limit)]
                rows = self._db.execute(
                    f"SELECT ts, person, role, text FROM turns WHERE {clauses} "
                    "ORDER BY id DESC LIMIT ?",
                    params,
                ).fetchall()
            return [
                {"ts": r[0], "person": r[1], "role": r[2], "text": r[3]}
                for r in rows
            ]
        except Exception:  # noqa: BLE001
            return []

    def count(self) -> int:
        if not self._available():
            return 0
        try:
            with self._lock:
                assert self._db is not None
                return int(self._db.execute("SELECT COUNT(*) FROM turns").fetchone()[0])
        except Exception:  # noqa: BLE001
            return 0
