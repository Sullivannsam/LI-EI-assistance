"""Launch desktop apps, URLs and files from Li Ei's voice commands.

Opening something is a real action on the user's machine, so it goes through
ActionGuard: owner/member permission plus ONE spoken confirmation. Deleting is
the only action that asks twice (see modules/coding.py).

Nothing uses a shell string: commands are argument lists, so a spoken app name
can never inject extra commands.
"""

from __future__ import annotations

import re
import shutil
import subprocess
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
        self.open_command = str(cfg.get("apps.open_command", "xdg-open"))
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

    def _resolve(self, value: str) -> tuple[list[str] | None, str, str]:
        """Return (argv, spoken label, error). Never returns a shell string."""
        raw = " ".join(str(value or "").split())
        if not raw:
            return None, "", "Empty app name"
        if self.is_url(raw):
            opener = shutil.which(self.open_command)
            if not opener:
                return None, raw, f"{self.open_command} is not installed, so I cannot open links"
            return [opener, raw], raw, ""

        key = raw.lower().strip("'\"")
        # A local file/folder: only inside the project or the home folder.
        if raw.startswith("~") or "/" in raw or "\\" in raw:
            candidate = Path(raw).expanduser().resolve()
            allowed = candidate == self.root or self.root in candidate.parents
            allowed = allowed or candidate == self.home or self.home in candidate.parents
            if allowed and candidate.exists():
                if not shutil.which(self.open_command):
                    return None, raw, f"{self.open_command} is not installed"
                return [self.open_command, str(candidate)], candidate.name, ""
            if not allowed:
                return None, raw, "I only open files inside your home or the Li Ei project folder"

        choices = self.aliases.get(key)
        if choices:
            found = self._first_available(choices)
            if found:
                return found, key, ""
            if self.open_command and shutil.which(self.open_command):
                return [self.open_command, key], key, ""

        if self.allow_path_commands and re.fullmatch(r"[A-Za-z0-9._+-]{1,80}", key):
            found = shutil.which(key)
            if found:
                return [found], key, ""
            if shutil.which("gtk-launch"):
                return ["gtk-launch", key], key, ""

        return None, key, f"I don't know how to open '{raw}'. Try a name from config.yaml or a URL."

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
        argv, label, error = self._resolve(target)
        if not argv:
            return {"ok": False, "error": error}
        denial = self._authorized(person, f"Open {label}", already_confirmed)
        if denial:
            return {"ok": False, "error": denial}
        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                cwd=str(self.root),
            )
        except OSError as exc:
            return {"ok": False, "error": f"Could not open {label}: {exc.__class__.__name__}"}
        command = " ".join(argv)
        self.guard.log("app.open", {"command": command[:500], "pid": proc.pid}, True, person, "")
        return {
            "ok": True,
            "opened": label,
            "command": command,
            "message": f"Opened {label}.",
        }

    def open_url(self, url: str, person: str = "Guest", already_confirmed: bool = False) -> dict[str, Any]:
        url = str(url or "").strip()
        if not self.is_url(url):
            return {"ok": False, "error": "That is not a web link I can open."}
        return self.open(url, person, already_confirmed=already_confirmed)
