"""Config loading: config.yaml + .env.

No secrets live in config.yaml. Environment variables are read from .env
(which python-dotenv loads) or from the real process environment.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


class Config:
    """Small dotted-path accessor over config.yaml."""

    def __init__(self, data: dict[str, Any], root: Path = ROOT) -> None:
        self.data = data
        self.root = root

    def get(self, path: str, default: Any = None) -> Any:
        """cfg.get('brain.ollama.model') -> 'li-ei:latest'."""
        node: Any = self.data
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def path(self, value: str) -> Path:
        """Resolve a configured path relative to the project folder."""
        p = Path(value).expanduser()
        return p if p.is_absolute() else (self.root / p)

    @staticmethod
    def env(name: str, default: str = "") -> str:
        return os.getenv(name, default)

    def require_env(self, name: str) -> str:
        value = os.getenv(name, "")
        if not value:
            raise RuntimeError(
                f"Environment variable {name} is empty. Add it to .env "
                f"(see .env.example)."
            )
        return value

    def validate(self) -> list[str]:
        """Return human-readable warnings about likely misconfiguration."""
        warnings: list[str] = []
        retired = ("claude-3-5-sonnet", "claude-3-sonnet", "claude-3-opus", "claude-2")
        for key in ("brain.anthropic.model", "vision.anthropic_model"):
            model = str(self.get(key, ""))
            if any(model.startswith(prefix) for prefix in retired):
                warnings.append(
                    f"{key} = {model!r} is a retired Claude model. "
                    "Use e.g. claude-sonnet-5-5 or claude-haiku-5-5."
                )
        backend = str(self.get("brain.backend", "anthropic")).lower()
        if backend == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
            warnings.append("ANTHROPIC_API_KEY is empty (brain.backend is anthropic).")
        if not self.get("home_assistant.token"):
            warnings.append("HA_TOKEN is empty - smart-home control will be unavailable.")
        for name in self.get("security.owners", []) or []:
            if not isinstance(name, str):
                warnings.append("security.owners must be a list of names.")
                break
        threshold = float(self.get("face.similarity_threshold", 0.42))
        if threshold < 0.3:
            warnings.append(
                f"face.similarity_threshold={threshold} is very low; strangers may be recognised."
            )
        return warnings

    def ensure_dirs(self) -> None:
        for relative in (
            self.get("logging.file", "data/logs/actions.log"),
            "data/faces/secret.key",
            "data/cache/keep.txt",
            "models/piper/keep.txt",
        ):
            path = self.path(relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.name == "keep.txt" and not path.exists():
                path.write_text("", encoding="utf-8")


def load_config(path: str | Path | None = None) -> Config:
    """Load .env, then config.yaml, then inject tokens from .env."""
    load_dotenv(ROOT / ".env", override=False)
    config_path = Path(path).expanduser() if path else (ROOT / "config.yaml")
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
    except FileNotFoundError as exc:
        raise RuntimeError(f"Config file not found: {config_path}") from exc
    except yaml.YAMLError as exc:
        raise RuntimeError(f"config.yaml is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError("config.yaml must contain a mapping at the top level")

    cfg = Config(data, root=config_path.parent)
    token_env = cfg.get("home_assistant.token_env", "HA_TOKEN")
    cfg.data.setdefault("home_assistant", {})["token"] = os.getenv(token_env, "")
    cfg.ensure_dirs()
    return cfg
