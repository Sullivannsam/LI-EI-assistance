"""Long-term household memory: small, local, crash-safe JSON store."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

_CTRL = re.compile(r"[\x00-\x1f\x7f`<>{}]")
MAX_FACTS = 200
MAX_LEN = 300


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", _CTRL.sub(" ", str(text))).strip()[:MAX_LEN]


class FactStore:
    """Facts like 'Sam likes the AC at 24'. Stored as [{fact, ts}], newest last."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
        out: list[dict[str, Any]] = []
        for item in data if isinstance(data, list) else []:
            if isinstance(item, str):          # old format: plain strings
                out.append({"fact": _clean(item), "ts": 0})
            elif isinstance(item, dict) and item.get("fact"):
                out.append({"fact": _clean(item["fact"]), "ts": item.get("ts", 0)})
        return out

    def _write(self, facts: list[dict[str, Any]]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(facts[-MAX_FACTS:], ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def add(self, fact: str) -> str | None:
        fact = _clean(fact)
        if not fact:
            return None
        with self._lock:
            facts = self._read()
            if any(f["fact"].lower() == fact.lower() for f in facts):
                return fact  # already known
            facts.append({"fact": fact, "ts": int(time.time())})
            self._write(facts)
        return fact

    def search(self, query: str, limit: int = 10) -> list[str]:
        words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
        with self._lock:
            facts = [f["fact"] for f in self._read()]
        if not words:
            return facts[-limit:]
        scored = [(sum(w in f.lower() for w in words), f) for f in facts]
        return [f for score, f in sorted(scored, key=lambda x: -x[0]) if score][:limit]

    def recent(self, n: int = 15) -> list[str]:
        with self._lock:
            return [f["fact"] for f in self._read()][-n:]

    def forget(self, query: str) -> int:
        words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
        if not words:
            return 0
        with self._lock:
            facts = self._read()
            keep = [f for f in facts if not all(w in f["fact"].lower() for w in words)]
            removed = len(facts) - len(keep)
            if removed:
                self._write(keep)
        return removed
