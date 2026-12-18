from modules.backups import BackupStore
from modules.coding import CodingTools


class Guard:
    """Deterministic confirmation guard: answers are popped in order."""

    def __init__(self, cfg, answers=None):
        from modules.security import ActionGuard
        self.real = ActionGuard(cfg)
        self.answers = list(answers if answers is not None else [True, True, True])
        self.prompts = []

    def check_permission(self, person, domain, service):
        return self.real.check_permission(person, domain, service)

    def confirm(self, description, person="unknown"):
        self.prompts.append(description)
        return bool(self.answers.pop(0)) if self.answers else False

    def confirm_optional(self, description, person="unknown", default=True):
        self.prompts.append(description)
        return bool(self.answers.pop(0)) if self.answers else default

    def log(self, *a, **kw):
        self.real.log(*a, **kw)


def owner_cfg(make_cfg, **extra):
    data = {
        "permissions.owner": {
            "allow_domains": ["file", "shell", "web", "learning", "history"],
            "deny_services": [],
        },
        "capabilities.coding_enabled": True,
        "capabilities.coding_confirm": True,
        "capabilities.delete_confirmations": 2,
        **extra,
    }
    return make_cfg(data)


def test_backup_restores_renamed_file(make_cfg):
    cfg = owner_cfg(make_cfg)
    (cfg.root / "notes.txt").write_text("important text")
    vault = BackupStore(cfg)

    item = vault.backup(cfg.root / "notes.txt", cfg.root, reason="before delete")
    assert item and item["id"] == "1"
    assert item["stored"] != "notes.txt"          # renamed in the vault
    (cfg.root / "notes.txt").unlink()

    assert [b["id"] for b in vault.list()] == ["1"]
    assert vault.find("1")["name"] == "notes.txt"
    assert vault.read("1")["content"] == "important text"

    done = vault.restore("1", cfg.root)
    assert done["ok"] and done["path"] == "notes.txt"
    assert (cfg.root / "notes.txt").read_text() == "important text"


def test_restore_keeps_existing_version(make_cfg):
    cfg = owner_cfg(make_cfg)
    (cfg.root / "a.txt").write_text("old")
    vault = BackupStore(cfg)
    first = vault.backup(cfg.root / "a.txt", cfg.root)
    (cfg.root / "a.txt").write_text("new")

    vault.restore("1", cfg.root)
    assert (cfg.root / "a.txt").read_text() == "old"
    assert len(vault.list()) == 2                  # 'new' was backed up too
    assert vault.find(first["id"])


def test_delete_needs_two_confirmations_and_backs_up_first(make_cfg, monkeypatch):
    cfg = owner_cfg(make_cfg)
    (cfg.root / "notes.txt").write_text("delete me")
    guard = Guard(cfg, answers=[True, False])
    tools = CodingTools(cfg, guard)

    result = tools.delete_file("notes.txt", "samm")
    assert result["ok"] is False
    assert (cfg.root / "notes.txt").exists()
    assert tools.backups.count() == 0
    assert len(guard.prompts) == 2                 # first yes, second no

    guard.answers = [True, True]
    result = tools.delete_file("notes.txt", "samm")
    assert result["ok"] is True
    assert not (cfg.root / "notes.txt").exists()
    assert result["backup_id"] == "1"
    assert tools.backups.read("1")["content"] == "delete me"
    assert "really sure" in guard.prompts[-1].lower()


def test_shell_delete_gets_second_check_and_backup(make_cfg, monkeypatch):
    cfg = owner_cfg(make_cfg)
    (cfg.root / "old.log").write_text("log data")
    guard = Guard(cfg, answers=[True, True])
    tools = CodingTools(cfg, guard)

    assert tools._is_delete_command("rm -f old.log")
    assert not tools._is_delete_command("git status")
    monkeypatch.setattr(
        "modules.coding.subprocess.run",
        lambda *a, **kw: type("R", (), {
            "returncode": 0, "stdout": "", "stderr": "",
        })(),
    )
    result = tools.run_command("rm -f old.log", "samm")
    assert result["ok"] and result["backups"] == ["1 (old.log)"]
    assert tools.backups.read("1")["content"] == "log data"
    assert len(guard.prompts) == 2


def test_restore_offers_to_read(make_cfg):
    cfg = owner_cfg(make_cfg)
    (cfg.root / "a.txt").write_text("hello")
    guard = Guard(cfg, answers=[True, True, True])  # delete x2, restore, read
    tools = CodingTools(cfg, guard)
    tools.delete_file("a.txt", "samm")
    guard.answers = [True, True]                    # restore + read
    result = tools.restore_backup("1", "samm")

    assert result["ok"] and result["read"] is True
    assert result["content"] == "hello"
    assert any("read it for you" in p for p in guard.prompts)
