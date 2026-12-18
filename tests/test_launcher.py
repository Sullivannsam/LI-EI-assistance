import modules.launcher as launcher_mod
from modules.brain import Brain
from modules.intents import LocalIntents
from modules.launcher import AppLauncher
from modules.security import ActionGuard


class Guard:
    def __init__(self, cfg, answers=None):
        self.real = ActionGuard(cfg)
        self.answers = list(answers or [])
        self.prompts = []

    def check_permission(self, person, domain, service):
        return self.real.check_permission(person, domain, service)

    def confirm(self, description, person="unknown"):
        self.prompts.append(description)
        return self.answers.pop(0) if self.answers else True

    def log(self, *a, **kw):
        pass


class Vision:
    def describe(self, *a):
        return ""


class HA:
    def device_summary(self, force=False):
        return "(none)"


def cfg_for(make_cfg):
    return make_cfg({
        "permissions.owner": {"allow_domains": ["app", "web", "learning"], "deny_services": []},
        "capabilities.apps_enabled": True,
        "capabilities.app_confirm": True,
        "apps.open_command": "xdg-open",
        "apps.allow_path_commands": True,
        "apps.aliases": {"terminal": ["fake-terminal"], "browser": ["xdg-open"]},
    })


def test_launch_app_resolves_alias_and_asks_once(make_cfg, monkeypatch):
    cfg = cfg_for(make_cfg)
    monkeypatch.setattr(
        launcher_mod.shutil, "which",
        lambda name: f"/usr/bin/{name}" if name in ("fake-terminal", "xdg-open") else None,
    )
    calls = []

    class Proc:
        pid = 123

    monkeypatch.setattr(
        launcher_mod.subprocess, "Popen",
        lambda argv, **kw: calls.append((argv, kw)) or Proc(),
    )
    guard = Guard(cfg, answers=[True])
    launcher = AppLauncher(cfg, guard)

    result = launcher.open("terminal", "samm")
    assert result["ok"] and result["opened"] == "terminal"
    assert calls[0][0] == ["/usr/bin/fake-terminal"]
    assert len(guard.prompts) == 1 and "terminal" in guard.prompts[0].lower()


def test_open_url_skips_prompt_when_user_just_asked(make_cfg, monkeypatch):
    cfg = cfg_for(make_cfg)
    monkeypatch.setattr(launcher_mod.shutil, "which", lambda name: f"/usr/bin/{name}")
    calls = []

    class Proc:
        pid = 1

    monkeypatch.setattr(
        launcher_mod.subprocess, "Popen",
        lambda argv, **kw: calls.append(argv) or Proc(),
    )
    guard = Guard(cfg)
    launcher = AppLauncher(cfg, guard)

    result = launcher.open_url("https://example.com/lesson", "samm", already_confirmed=True)
    assert result["ok"]
    assert calls == [["/usr/bin/xdg-open", "https://example.com/lesson"]]
    assert guard.prompts == []


def test_guest_cannot_launch(make_cfg, monkeypatch):
    cfg = cfg_for(make_cfg)
    called = []
    monkeypatch.setattr(
        launcher_mod.shutil, "which",
        lambda name: "/usr/bin/fake-terminal" if name == "fake-terminal" else None,
    )
    monkeypatch.setattr(launcher_mod.subprocess, "Popen", lambda *a, **k: called.append(a))
    launcher = AppLauncher(cfg, Guard(cfg))
    result = launcher.open("terminal", "Guest")
    assert not result["ok"] and "not allowed" in result["error"].lower()
    assert called == []


def test_research_then_open_it_for_me(make_cfg, monkeypatch):
    cfg = cfg_for(make_cfg)
    brain = Brain(cfg, HA(), Vision(), Guard(cfg))
    brain.web.research = lambda q: {
        "ok": True, "question": q, "digest": "found a good lesson",
        "sources": ["https://example.com/lesson"],
    }
    brain.guard.confirm_optional = lambda *a, **k: True
    monkeypatch.setattr(launcher_mod.shutil, "which", lambda name: f"/usr/bin/{name}")
    calls = []

    class Proc:
        pid = 9

    monkeypatch.setattr(
        launcher_mod.subprocess, "Popen",
        lambda argv, **kw: calls.append(argv) or Proc(),
    )

    research = brain.execute_tool("deep_research", {"question": "lesson"}, "samm", {})
    assert research["ok"] and research["sources"]
    opened = brain.execute_tool("open_last", {"confirmed": True}, "samm", {})
    assert opened["ok"]
    assert calls == [["/usr/bin/xdg-open", "https://example.com/lesson"]]


class StubBrain:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def execute_tool(self, name, args, person, permissions):
        self.calls.append((name, args, person))
        return self.result

    def remember_turn(self, *a, **kw):
        pass


def test_voice_shortcuts_for_open(make_cfg):
    opened = StubBrain({"ok": True, "message": "Opened it."})
    intents = LocalIntents(opened, make_cfg())
    assert intents.try_handle("Can you open it for me?", "samm") == "Opened it."
    assert opened.calls[-1] == ("open_last", {"confirmed": True}, "samm")

    launched = StubBrain({"ok": True, "message": "Opened terminal."})
    intents = LocalIntents(launched, make_cfg())
    assert intents.try_handle("open the terminal", "samm") == "Opened terminal."
    assert launched.calls[-1] == ("open_app", {"name": "terminal"}, "samm")
