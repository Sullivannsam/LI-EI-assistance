"""Shared Anthropic client (one connection pool, sane timeouts and retries)."""

from __future__ import annotations

import threading
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config

_clients: dict[tuple, Any] = {}
_lock = threading.Lock()


def anthropic_client(cfg: "Config") -> Any:
    """Return a cached Anthropic client.

    The old code built a new client for every utterance and used the SDK's
    default 10 minute timeout - a dropped connection would freeze the
    assistant for ten minutes. Voice needs short timeouts and a couple of
    quick retries, then a spoken error.
    """
    import anthropic

    api_key = cfg.require_env("ANTHROPIC_API_KEY")
    timeout = float(cfg.get("brain.anthropic.timeout", 25))
    retries = int(cfg.get("brain.anthropic.max_retries", 2))
    key = (api_key, timeout, retries)
    with _lock:
        client = _clients.get(key)
        if client is None:
            client = anthropic.Anthropic(api_key=api_key, timeout=timeout, max_retries=retries)
            _clients[key] = client
        return client


def reset_clients() -> None:
    with _lock:
        _clients.clear()
