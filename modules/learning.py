"""Self-learning for Li Ei: facts, reusable skills and learned notes.

Li Ei learns in three local ways:
  1. facts extracted automatically from what you say ("I prefer the AC at 24"),
  2. skills she writes down when she works out how to do something multi-step,
  3. notes saved from web research so knowledge stays after the session ends.

Everything is plain JSON/JSONL under data/knowledge/ and data/cache/facts.json.
No cloud service, no API key, no training run needed.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from .memory import FactStore

_FACT_PATTERNS = (
    re.compile(r"\bmy name is ([^.,!?]{2,60})", re.I),
    re.compile(r"\b(?:i (?:like|prefer|love|hate|need|want)|remember that) ([^.,!?]{3,120})", re.I),
    re.compile(r"\bmy ([a-z ]{2,30}) is ([^.,!?]{2,60})", re.I),
)
_MAX_NOTES = 500


class LearningStore:
    """Local knowledge base shared with the brain's fact store."""

    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self.enabled = bool(cfg.get("capabilities.auto_learn", True))
        self.facts = FactStore(cfg.path("data/cache/facts.json"))
        self.skills_path = cfg.path("data/knowledge/skills.json")
        self.notes_path = cfg.path("data/knowledge/notes.jsonl")
        self._lock = threading.Lock()
        for path in (self.skills_path, self.notes_path):
            path.parent.mkdir(parents=True, exist_ok=True)

    # ---------- facts ----------

    def learn_fact(self, fact: str) -> str | None:
        return self.facts.add(fact)

    def search_facts(self, query: str, limit: int = 10) -> list[str]:
        return self.facts.search(query, limit)

    def observe(self, person: str, user_text: str, reply: str = "") -> list[str]:
        """Pull durable facts out of an ordinary conversation. Never stores secrets."""
        if not self.enabled or person == "Guest":
            return []
        text = " ".join(str(user_text).split())
        if len(text) > 600 or re.search(r"(password|api[_ -]?key|token|secret|credit card)", text, re.I):
            return []
        learned: list[str] = []
        for pattern in _FACT_PATTERNS:
            for match in pattern.finditer(text):
                fact = f"{person}: {' '.join(g for g in match.groups() if g).strip()}"
                saved = self.facts.add(fact)
                if saved and saved not in learned:
                    learned.append(saved)
        return learned

    # ---------- notes (research memory) ----------

    def add_note(self, title: str, text: str, source: str = "") -> bool:
        if not self.enabled or not str(text).strip():
            return False
        record = {
            "title": " ".join(str(title).split())[:200],
            "text": " ".join(str(text).split())[:8000],
            "source": str(source)[:500],
            "ts": int(time.time()),
        }
        try:
            with self._lock:
                lines = []
                if self.notes_path.exists():
                    lines = [l for l in self.notes_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                lines.append(json.dumps(record, ensure_ascii=False))
                tmp = self.notes_path.with_suffix(".tmp")
                tmp.write_text("\n".join(lines[-_MAX_NOTES:]) + "\n", encoding="utf-8")
                os.replace(tmp, self.notes_path)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _notes(self) -> list[dict[str, Any]]:
        if not self.notes_path.exists():
            return []
        out: list[dict[str, Any]] = []
        try:
            for line in self.notes_path.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                if isinstance(item, dict):
                    out.append(item)
        except (OSError, json.JSONDecodeError):
            return []
        return out

    def search_notes(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        words = [w for w in re.findall(r"\w+", str(query).lower()) if len(w) > 2]
        notes = self._notes()
        if not words:
            return notes[-limit:]
        scored = [
            (sum(w in f"{n.get('title','')} {n.get('text','')}".lower() for w in words), n)
            for n in notes
        ]
        return [n for score, n in sorted(scored, key=lambda x: -x[0]) if score][:limit]

    # ---------- skills ----------

    def _read_skills(self) -> dict[str, dict[str, Any]]:
        try:
            data = json.loads(self.skills_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def save_skill(self, name: str, description: str, steps: str) -> bool:
        if not self.enabled:
            return False
        name = " ".join(str(name).split()).lower()[:80]
        if not name:
            return False
        record = {
            "name": name,
            "description": " ".join(str(description).split())[:500],
            "steps": " ".join(str(steps).split())[:4000],
            "ts": int(time.time()),
        }
        try:
            with self._lock:
                skills = self._read_skills()
                skills[name] = record
                tmp = self.skills_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(skills, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp, self.skills_path)
            return True
        except Exception:  # noqa: BLE001
            return False

    def list_skills(self) -> list[str]:
        return sorted(self._read_skills())

    def get_skill(self, name: str) -> dict[str, Any] | None:
        return self._read_skills().get(" ".join(str(name).split()).lower())
