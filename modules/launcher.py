"""Launch desktop apps, URLs and files from Li Ei's voice commands.

Opening something is a real action on the user's machine, so it goes through
ActionGuard: owner/member permission plus ONE spoken confirmation. Deleting is
the only action that asks twice (see modules/coding.py).

Nothing uses a shell string: commands are argument lists, so a spoken app name
can never inject extra commands.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config
    from .security import ActionGuard


class AppLauncher:
    def __init__(self, cfg: "Config", guard: "ActionGuard") -> None:
        self.cfg = cfg
        self.guard = guard
        self.root: Path = cfg.root.resolve()
        self.home: Path = Path.home().resolve()
        self.enabled = bool(cfg.get("capabilities.apps_enabled", True))
        self.confirm = bool(cfg.get("capabilities.app_confirm", True))
        default_open = "explorer" if sys.platform.startswith("win") else "xdg-open"
        configured = str(cfg.get("apps.open_command", "auto"))
        self.open_command = default_open if configured.lower() in ("auto", "", "default") else configured
        self.allow_path_commands = bool(cfg.get("apps.allow_path_commands", True))
        aliases = cfg.get("apps.aliases", {}) or {}
        self.aliases: dict[str, list[str]] = {
            " ".join(str(k).lower().split()): [str(c) for c in v]
            for k, v in aliases.items()
            if isinstance(v, list)
        }

    # ---------- resolution ----------

    @staticmethod
    def is_url(value: str) -> bool:
        return str(value).lower().startswith(("http://", "https://", "file://"))

    @staticmethod
    def _first_available(candidates: list[str]) -> list[str] | None:
        for candidate in candidates:
            found = shutil.which(candidate)
            if found:
                return [found]
        return None

    def _resolve(self, value: str) -> tuple[list[str] | None, str, str, str]:
        """Return (argv, spoken label, error, mode). mode is 'argv' or 'osstart'."""
        raw = " ".join(str(value or "").split())
        if not raw:
            return None, "", "Empty app name", "argv"
        if self.is_url(raw):
            if sys.platform.startswith("win"):
                return [raw], raw, "", "osstart"
            opener = shutil.which(self.open_command) or shutil.which("xdg-open")
            if not opener:
                return None, raw, "No system opener is installed, so I cannot open links", "argv"
            return [opener, raw], raw, "argv"

        key = raw.lower().strip("'\"")
        # A local file/folder: only inside the project or the home folder.
        if raw.startswith("~") or "/" in raw or "\\" in raw or re.match(r"^[A-Za-z]:", raw):
            candidate = Path(raw).expanduser().resolve()
            allowed = candidate == self.root or self.root in candidate.parents
            allowed = allowed or candidate == self.home or self.home in candidate.parents
            if allowed and candidate.exists():
                if sys.platform.startswith("win"):
                    return [str(candidate)], candidate.name, "", "osstart"
                opener = shutil.which(self.open_command) or shutil.which("xdg-open")
                if not opener:
                    return None, raw, "No system opener is installed", "argv"
                return [opener, str(candidate)], candidate.name, "argv"
            if not allowed:
                return None, raw, "I only open files inside your home or the Li Ei project folder", "argv"

        choices = self.aliases.get(key)
        if choices:
            found = self._first_available(choices)
            if found:
                return found, key, "", "argv"
            if sys.platform.startswith("win"):
                return ["cmd", "/c", "start", "", key], key, "", "argv"
            opener = shutil.which(self.open_command) or shutil.which("xdg-open")
            if opener:
                return [opener, key], key, "", "argv"

        if self.allow_path_commands and re.fullmatch(r"[A-Za-z0-9._+\- ]{1,80}", key):
            found = shutil.which(key)
            if found:
                return [found], key, "", "argv"
            if shutil.which("gtk-launch"):
                return ["gtk-launch", key], key, "", "argv"
            if sys.platform.startswith("win"):
                return ["cmd", "/c", "start", "", key], key, "", "argv"

        return None, key, f"I don't know how to open '{raw}'. Try a name from config.yaml or a URL.", "argv"

    # ---------- permission + launch ----------

    def _authorized(self, person: str, description: str, already_confirmed: bool) -> str:
        if not self.enabled:
            return "App launching is disabled in config.yaml"
        ok, reason = self.guard.check_permission(person, "app", "open")
        if not ok:
            self.guard.log("app.open", {"description": description}, False, person, reason)
            return reason
        if self.confirm and not already_confirmed:
            if not self.guard.confirm(description, person):
                self.guard.log("app.open", {"description": description}, False, person, "No confirmation")
                return "You did not confirm that action"
        return ""

    def open(self, target: str, person: str = "Guest", already_confirmed: bool = False) -> dict[str, Any]:
        argv, label, error, mode = self._resolve(target)
        if not argv:
            return {"ok": False, "error": error}
        denial = self._authorized(person, f"Open {label}", already_confirmed)
        if denial:
            return {"ok": False, "error": denial}
        try:
            if mode == "osstart" and hasattr(os, "startfile"):
                os.startfile(argv[0])  # type: ignore[attr-defined]
                command = argv[0]
                pid = 0
            else:
                popen_kwargs: dict[str, Any] = {
                    "stdin": subprocess.DEVNULL,
                    "stdout": subprocess.DEVNULL,
                    "stderr": subprocess.DEVNULL,
                    "cwd": str(self.root),
                }
                if sys.platform.startswith("win"):
                    popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
                else:
                    popen_kwargs["start_new_session"] = True
                proc = subprocess.Popen(argv, **popen_kwargs)
                command = " ".join(argv)
                pid = proc.pid
        except OSError as exc:
            return {"ok": False, "error": f"Could not open {label}: {exc.__class__.__name__}"}
        self.guard.log("app.open", {"command": str(command)[:500], "pid": pid}, True, person, "")
        return {
            "ok": True,
            "opened": label,
            "command": str(command),
            "message": f"Opened {label}.",
        }

    def open_url(self, url: str, person: str = "Guest", already_confirmed: bool = False) -> dict[str, Any]:
        url = str(url or "").strip()
        if not self.is_url(url):
            return {"ok": False, "error": "That is not a web link I can open."}
        return self.open(url, person, already_confirmed=already_confirmed)
