"""Short-lived 'read it for me' shelf for Li Ei.

After a research run or a page fetch, Li Ei asks before reading the whole
thing out loud. The result stays here so a later "can you read it for me?"
works without repeating the search.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any


class PendingReads:
    def __init__(self, limit: int = 10) -> None:
        self._items: deque[dict[str, Any]] = deque(maxlen=max(1, limit))
        self._count = 0

    def add(
        self, title: str, text: str, kind: str = "research", sources: list[str] | None = None
    ) -> str:
        self._count += 1
        ident = str(self._count)
        self._items.append({
            "id": ident,
            "title": " ".join(str(title).split())[:200],
            "text": str(text),
            "kind": kind,
            "sources": [str(s) for s in (sources or [])][:10],
            "ts": time.time(),
        })
        return ident

    def last(self) -> dict[str, Any] | None:
        return dict(self._items[-1]) if self._items else None

    def get(self, identifier: str) -> dict[str, Any] | None:
        key = str(identifier or "").strip().lstrip("#")
        for item in self._items:
            if key and (item["id"] == key or item["title"].lower() == key.lower()):
                return dict(item)
        return None

    def clear(self) -> None:
        self._items.clear()
