"""Coding and Linux tools for Li Ei: read, list, write, delete, backup, run.

The model never gets unrestricted access. Every path is confined to the
project folder, every mutating action is confirmed out loud when configured,
DELETE actions need a second "are you really sure" confirmation and are always
backed up (with a new name) before anything is removed. Everything is logged.
"""

from __future__ import annotations

import glob
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any, TYPE_CHECKING

from .backups import BackupStore

if TYPE_CHECKING:
    from .config import Config
    from .security import ActionGuard

_DELETE_COMMANDS = {"rm", "unlink", "rmdir", "shred"}
_COMMAND_SPLIT = re.compile(r"&&|\|\||;")


class CodingTools:
    def __init__(self, cfg: "Config", guard: "ActionGuard", backups: BackupStore | None = None) -> None:
        self.cfg = cfg
        self.guard = guard
        self.root: Path = cfg.root.resolve()
        self.backups = backups or BackupStore(cfg)
        self.enabled = bool(cfg.get("capabilities.coding_enabled", True))
        self.confirm = bool(cfg.get("capabilities.coding_confirm", True))
        self.delete_checks = max(1, int(cfg.get("capabilities.delete_confirmations", 2)))
        self.timeout = int(cfg.get("capabilities.command_timeout_seconds", 30))
        self.max_output = int(cfg.get("capabilities.command_max_output", 12000))
        self.max_file = int(cfg.get("capabilities.file_max_bytes", 40000))

    # ---------- path safety ----------

    def _path(self, value: str) -> tuple[Path | None, str]:
        """Resolve inside the project only (blocks ../ and absolute escapes)."""
        raw = str(value or "").strip()
        if not raw:
            return None, "Empty path"
        candidate = (self.root / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            return None, "That path is outside the Li Ei project folder"
        return candidate, ""

    # ---------- delete detection and confirmation ----------

    @staticmethod
    def _is_delete_command(text: str) -> bool:
        for part in _COMMAND_SPLIT.split(text):
            try:
                parts = shlex.split(part.strip())
            except ValueError:
                continue
            if not parts:
                continue
            command = Path(parts[0]).name.lower()
            if command in ("sudo", "env") and len(parts) > 1:
                command = Path(parts[1]).name.lower()
            if command in _DELETE_COMMANDS or "-delete" in parts:
                return True
        return False

    @staticmethod
    def _delete_targets(text: str) -> list[str]:
        """Best-effort list of file names a delete command will remove."""
        targets: list[str] = []
        for part in _COMMAND_SPLIT.split(text):
            try:
                parts = shlex.split(part.strip())
            except ValueError:
                continue
            start = 2 if parts and Path(parts[0]).name.lower() in ("sudo", "env") else 1
            for token in parts[start:]:
                if not token or token.startswith("-"):
                    continue
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", token):
                    continue
                targets.append(token)
        return targets

    def _authorized(
        self,
        person: str,
        domain: str,
        description: str,
        target: str = "",
        *,
        deletes: bool = False,
    ) -> str:
        if not self.enabled:
            return "Coding tools are disabled in config.yaml"
        ok, reason = self.guard.check_permission(person, domain, "execute")
        if not ok:
            self.guard.log(domain, {"description": description}, False, person, reason)
            return reason
        if not (self.confirm or deletes):
            return ""

        if not self.guard.confirm(description, person):
            self.guard.log(domain, {"description": description}, False, person, "No spoken confirmation")
            return "You did not confirm that action"

        if deletes and self.delete_checks >= 2:
            second = (
                f"Are you really sure you want to delete {target or description.lower()}? "
                "I will back it up first so you can restore it"
            )
            if not self.guard.confirm(second, person):
                self.guard.log(
                    domain, {"description": description, "second_check": second},
                    False, person, "No second delete confirmation",
                )
                return "You did not confirm the second delete check; nothing was deleted"
        return ""

    def _permitted(self, person: str, action: str) -> str:
        """Permission check for read/restore/list (no confirmation by itself)."""
        if not self.enabled:
            return "Coding tools are disabled in config.yaml"
        ok, reason = self.guard.check_permission(person, "file", action)
        if not ok:
            self.guard.log(f"file.{action}", {"action": action}, False, person, reason)
        return "" if ok else reason

    # ---------- reading ----------

    def read_file(self, path: str) -> dict[str, Any]:
        # The brain checks the person's 'file' permission before calling this.
        target, err = self._path(path)
        if err:
            return {"ok": False, "error": err}
        assert target is not None
        try:
            if not target.exists():
                return {"ok": False, "error": f"No such file: {path}"}
            if target.is_dir():
                return {"ok": True, "listing": [p.name for p in sorted(target.iterdir())][:200]}
            data = target.read_bytes()[: self.max_file]
            return {"ok": True, "path": str(target.relative_to(self.root)), "content": data.decode("utf-8", "replace")}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}

    def list_dir(self, path: str = ".") -> dict[str, Any]:
        target, err = self._path(path)
        if err:
            return {"ok": False, "error": err}
        assert target is not None
        try:
            entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
            return {"ok": True, "path": str(target.relative_to(self.root)), "entries": entries[:300]}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}

    # ---------- writing / deleting ----------

    def write_file(self, path: str, content: str, person: str = "Guest") -> dict[str, Any]:
        denial = self._authorized(person, "file", f"Write the file {path}", path)
        if denial:
            return {"ok": False, "error": denial}
        target, err = self._path(path)
        if err:
            return {"ok": False, "error": err}
        assert target is not None
        try:
            if target.exists():
                self.backups.backup(target, self.root, reason="before overwrite")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(content), encoding="utf-8")
            self.guard.log("file.write", {"path": str(target.relative_to(self.root))}, True, person, "")
            return {"ok": True, "path": str(target.relative_to(self.root)), "bytes": len(str(content))}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}

    def delete_file(self, path: str, person: str = "Guest") -> dict[str, Any]:
        target, err = self._path(path)
        if err:
            return {"ok": False, "error": err}
        assert target is not None
        if target == self.root:
            return {"ok": False, "error": "I will not delete the whole project folder"}
        if not target.exists():
            return {"ok": False, "error": f"No such file or folder: {path}"}
        shown = str(target.relative_to(self.root))
        denial = self._authorized(person, "file", f"Delete {shown}", shown, deletes=True)
        if denial:
            return {"ok": False, "error": denial}

        item = self.backups.backup(target, self.root, reason="before delete")
        if not item:
            return {"ok": False, "error": "I could not make a backup, so I did not delete anything"}
        try:
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        except OSError as exc:
            return {"ok": False, "error": f"Delete failed ({exc.__class__.__name__}); the backup is safe: {item['id']}"}
        self.guard.log(
            "file.delete", {"path": shown, "backup_id": item["id"]}, True, person, ""
        )
        return {
            "ok": True,
            "deleted": shown,
            "backup_id": item["id"],
            "message": (
                f"Deleted {shown}. I renamed the backup to {item['stored']} and saved it as "
                f"backup {item['id']}. Say 'restore backup {item['id']}' to get it back."
            ),
        }

    # ---------- shell ----------

    def run_command(self, command: str, person: str = "Guest") -> dict[str, Any]:
        text = " ".join(str(command).split())
        if not text:
            return {"ok": False, "error": "Empty command"}
        deletes = self._is_delete_command(text)
        denial = self._authorized(
            person, "shell", f"Run the command: {text}", text, deletes=deletes
        )
        if denial:
            return {"ok": False, "error": denial}
        try:
            parts = shlex.split(text)
            if not parts:
                return {"ok": False, "error": "Empty command"}
            backed_up: list[str] = []
            if deletes:
                for token in self._delete_targets(text):
                    matches = (
                        glob.glob(token, root_dir=str(self.root))
                        if glob.has_magic(token) else [token]
                    )
                    for match in matches or [token]:
                        candidate = Path(match)
                        if candidate.is_absolute():
                            target = candidate.resolve()
                            if not target.exists():
                                continue
                            item = self.backups.backup(
                                target, self.root, reason="before shell delete", allow_absolute=True
                            )
                        else:
                            target, err = self._path(match)
                            if err or not target or not target.exists() or target == self.root:
                                continue
                            item = self.backups.backup(target, self.root, reason="before shell delete")
                        if not item:
                            return {
                                "ok": False,
                                "error": f"Could not back up {match}; the delete command was cancelled",
                            }
                        backed_up.append(f"{item['id']} ({item['name']})")
            result = subprocess.run(
                parts,
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            output = (result.stdout + result.stderr)[: self.max_output]
            self.guard.log(
                "shell.exec", {"command": text[:500], "code": result.returncode, "backups": backed_up},
                True, person, "",
            )
            return {
                "ok": result.returncode == 0,
                "code": result.returncode,
                "output": output,
                "backups": backed_up,
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"Command timed out after {self.timeout}s"}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}

    # ---------- backup vault ----------

    def list_backups(self, person: str = "Guest") -> dict[str, Any]:
        denial = self._permitted(person, "use")
        if denial:
            return {"ok": False, "error": denial}
        items = self.backups.list()
        return {
            "ok": True,
            "backups": items,
            "message": (
                "Ask the user which backup they want to restore, then call restore_backup with its id."
                if items else "No backups yet; nothing has been deleted."
            ),
        }

    def restore_backup(self, identifier: str, person: str = "Guest") -> dict[str, Any]:
        denial = self._authorized(person, "file", f"Restore backup {identifier}", str(identifier))
        if denial:
            return {"ok": False, "error": denial}
        result = self.backups.restore(str(identifier), self.root)
        if not result.get("ok"):
            return result
        self.guard.log("file.restore", result, True, person, "")
        wants = self.guard.confirm_optional(
            f"Restored {result['name']}. Would you like me to read it for you?",
            person,
            default=False,
        )
        if wants:
            content = self.backups.read(str(identifier), self.max_file)
            return {**result, "read": True, "content": content.get("content", "")}
        return {
            **result,
            "read": False,
            "message": f"Restored {result['name']}. Say 'can you read it for me' if you want me to read it.",
        }

    def read_backup(self, identifier: str, person: str = "Guest") -> dict[str, Any]:
        denial = self._permitted(person, "read")
        if denial:
            return {"ok": False, "error": denial}
        result = self.backups.read(str(identifier), self.max_file)
        self.guard.log("file.read_backup", {"id": str(identifier)}, result.get("ok", False), person, "")
        return result
