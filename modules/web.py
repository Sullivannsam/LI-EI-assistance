"""Online/offline web access for Li Ei: DuckDuckGo search and light research.

No cloud AI key and no extra dependency: plain HTTPS through ``requests`` plus
stdlib HTML parsing. When the machine is offline every method returns an empty
result or a short offline notice instead of hanging, so Li Ei keeps working
from local memory, Ollama and her learned notes.
"""

from __future__ import annotations

import html
import re
import threading
import time
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

import requests

_UA = "Mozilla/5.0 (compatible; LiEiHome/1.0; +local voice assistant)"
_TAG = re.compile(r"<[^>]+>")


class _DDGParser(HTMLParser):
    """Extract DuckDuckGo HTML-lite result titles, URLs and snippets."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None
        self._field = ""
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        cls = dict(attrs).get("class", "").split()
        if "result__a" in cls:
            self._current = {"title": "", "url": dict(attrs).get("href", ""), "snippet": ""}
            self._field = "title"
            self._buf = []
        elif self._current is not None and ("result__snippet" in cls or "result__url" in cls):
            self._field = "snippet"
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._field:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if not self._field:
            return
        if tag not in ("a", "div", "td"):
            return
        text = " ".join("".join(self._buf).split())
        if self._current is not None:
            self._current[self._field] = (self._current[self._field] + " " + text).strip()
        self._field = ""
        self._buf = []
        if self._current is not None and self._current.get("title"):
            if self._current not in self.results:
                self.results.append(self._current)
            self._current = None


def _clean(text: str) -> str:
    return " ".join(html.unescape(_TAG.sub(" ", text)).split())


def _real_url(href: str) -> str:
    if href.startswith("//"):
        href = "https:" + href
    if "uddg=" in href:
        found = parse_qs(urlparse(href).query).get("uddg")
        if found:
            return found[0]
    return href


class WebAccess:
    """Connection-aware search/fetch/research with a small in-process cache."""

    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self.mode = str(cfg.get("capabilities.online", "auto")).lower()
        self.timeout = float(cfg.get("capabilities.web_timeout", 10))
        self.max_results = int(cfg.get("capabilities.web_max_results", 5))
        self.research_pages = int(cfg.get("capabilities.research_pages", 3))
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, Any]] = {}
        self._online: bool | None = None
        self._checked = 0.0
        self.cache_seconds = float(cfg.get("capabilities.web_cache_seconds", 600))

    @property
    def enabled(self) -> bool:
        return self.mode in ("auto", "online")

    def online(self, force: bool = False) -> bool:
        """Cheap connectivity check, cached for a minute. Offline mode never dials out."""
        if self.mode == "offline":
            return False
        now = time.monotonic()
        if not force and self._online is not None and now - self._checked < 60:
            return self._online
        with self._lock:
            try:
                requests.get("https://duckduckgo.com", timeout=min(3.0, self.timeout), headers={"User-Agent": _UA})
                self._online = True
            except Exception:  # noqa: BLE001 - offline is a normal state
                self._online = False
            self._checked = now
        return self._online

    def status(self) -> str:
        if self.mode == "offline":
            return "offline (forced)"
        return "online" if self.online() else "offline (no connection)"

    def _cached(self, key: str) -> Any | None:
        hit = self._cache.get(key)
        if hit and time.monotonic() - hit[0] < self.cache_seconds:
            return hit[1]
        return None

    def _remember(self, key: str, value: Any) -> Any:
        self._cache[key] = (time.monotonic(), value)
        if len(self._cache) > 200:
            for old in list(self._cache)[:50]:
                self._cache.pop(old, None)
        return value

    def search(self, query: str, max_results: int | None = None) -> list[dict[str, str]]:
        """Return [{title, url, snippet}]. Empty when offline or disabled."""
        query = " ".join(str(query).split())
        if not query or not self.enabled or not self.online():
            return []
        key = f"search:{query.lower()}"
        hit = self._cached(key)
        if hit is not None:
            return hit[:max_results or self.max_results]
        try:
            response = requests.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers={"User-Agent": _UA},
                timeout=self.timeout,
            )
            response.raise_for_status()
        except Exception:  # noqa: BLE001
            self._online = False
            return []
        parser = _DDGParser()
        parser.feed(response.text)
        results: list[dict[str, str]] = []
        seen: set[str] = set()
        for item in parser.results:
            url = _real_url(item.get("url", ""))
            if not url.startswith(("http://", "https://")) or url in seen:
                continue
            seen.add(url)
            results.append({
                "title": _clean(item.get("title", ""))[:200],
                "url": url,
                "snippet": _clean(item.get("snippet", ""))[:400],
            })
            if len(results) >= (max_results or self.max_results):
                break
        return self._remember(key, results)

    def fetch(self, url: str, limit: int = 5000) -> str:
        """Fetch one page as trimmed plain text. Refuses non-HTTP schemes."""
        if not self.enabled or not self.online():
            return ""
        url = _real_url(str(url))
        if not url.startswith(("http://", "https://")):
            return ""
        key = f"fetch:{url}"
        hit = self._cached(key)
        if hit is not None:
            return hit[:limit]
        try:
            response = requests.get(url, headers={"User-Agent": _UA}, timeout=self.timeout)
            response.raise_for_status()
        except Exception:  # noqa: BLE001
            return ""
        text = _clean(response.text)[:limit]
        return self._remember(key, text)

    @staticmethod
    def _queries(question: str) -> list[str]:
        q = " ".join(str(question).split())
        stop = {"what", "is", "the", "a", "an", "how", "do", "i", "to", "why", "when", "who", "tell", "me", "about"}
        terms = [w for w in re.findall(r"[\w'-]+", q.lower()) if w not in stop and len(w) > 2]
        focus = " ".join(terms[:6])
        out = [q]
        if focus and focus.lower() != q.lower():
            out.append(focus)
            out.append(f"{focus} guide")
        return list(dict.fromkeys(out))[:3]

    def research(self, question: str) -> dict[str, Any]:
        """Gather several sources into a compact digest the local model can use."""
        if not self.enabled or not self.online():
            return {
                "ok": False,
                "error": "Offline: I can only use what I already know and what I have learned.",
                "sources": [],
                "digest": "",
            }
        found: list[dict[str, str]] = []
        seen: set[str] = set()
        for query in self._queries(question):
            for item in self.search(query):
                if item["url"] in seen:
                    continue
                seen.add(item["url"])
                found.append(item)
        found = found[: max(self.max_results, self.research_pages) * 2]
        lines = [f"Research question: {question}", "Sources found:"]
        for i, item in enumerate(found[: self.research_pages], 1):
            body = self.fetch(item["url"], limit=2500)
            lines.append(
                f"[{i}] {item['title']}\nURL: {item['url']}\nSnippet: {item['snippet']}\n"
                f"Page: {body or '(page could not be read)'}"
            )
        if len(found) > self.research_pages:
            lines.append("More sources: " + ", ".join(i["url"] for i in found[self.research_pages : self.research_pages + 5]))
        return {
            "ok": True,
            "question": question,
            "sources": [i["url"] for i in found],
            "digest": "\n\n".join(lines)[:12000],
        }
