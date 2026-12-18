import pytest

import modules.brain as brain_mod
from modules.brain import Brain
from modules.home_assistant import HomeAssistant
from modules.intents import LocalIntents, normalise
from modules.security import ActionGuard
from tests.test_home_assistant import Resp, STATES


class NoVision:
    def describe(self, *a): return ""


@pytest.fixture
def world(make_cfg):
    cfg = make_cfg({"home_assistant.use_areas": False,
                    "permissions.owner": {"allow_domains": ["light", "switch", "climate", "lock"], "deny_services": []},
                    "permissions.member": {"allow_domains": ["light", "switch", "climate"], "deny_services": []}})
    ha = HomeAssistant(cfg)
    calls = []
    def fake(method, url, **kw):
        if url.endswith("/api/states"):
            return Resp(data=STATES)
        calls.append((url.split("/api/services/")[-1], kw.get("json")))
        return Resp(data=[])
    ha.session.request = fake
    brain = Brain(cfg, ha, NoVision(), ActionGuard(cfg))
    return LocalIntents(brain, cfg), calls, brain


def test_normalise():
    assert normalise("Could you please turn on the light.") == "turn on the light"
    assert normalise("Please turn on the kitchen light!") == "turn on the kitchen light"
    assert normalise("Turn off the fan please.") == "turn off the fan"


def test_turn_on_light_runs_locally(world):
    intents, calls, brain = world
    reply = intents.try_handle("Turn on the kitchen light", "samm")
    assert reply == "Okay, kitchen light turned on."
    assert calls == [("light/turn_on", {"entity_id": "light.kitchen_ceiling"})]
    assert list(brain.messages)[-1]["content"] == reply          # LLM context stays consistent


def test_both_word_orders_and_switches(world):
    intents, calls, _ = world
    assert intents.try_handle("turn the fan off", "samm")
    assert calls[-1][0] == "switch/turn_off"
    assert intents.try_handle("switch on fan", "samm")
    assert calls[-1] == ("switch/turn_on", {"entity_id": "switch.fan"})


def test_brightness_and_temperature(world):
    intents, calls, _ = world
    assert "50 percent" in intents.try_handle("set the kitchen light to 50 percent", "samm")
    assert calls[-1] == ("light/turn_on", {"entity_id": "light.kitchen_ceiling", "brightness": 128})
    assert "24 degrees" in intents.try_handle("set the air conditioner to 24 degrees", "samm")
    assert calls[-1][0] == "climate/set_temperature" and calls[-1][1]["temperature"] == 24.0
    assert intents.try_handle("set temperature to 23", "samm") is not None    # single climate entity


def test_falls_through_when_unsure(world):
    intents, calls, _ = world
    for phrase in [
        "turn on the bedroom light",                       # two bedroom lights: ambiguous
        "turn on the garage light",                        # unknown
        "turn on the kitchen light and the fan",           # two commands
        "turn off everything",                             # not a device
        "what is the weather like",
        "set the kitchen light to 150 percent",
        "turn on the front door",                          # lock is not a light/switch
    ]:
        assert intents.try_handle(phrase, "samm") is None, phrase
    assert calls == []


def test_permissions_still_enforced(world):
    intents, calls, _ = world
    reply = intents.try_handle("turn on the kitchen light", "Guest")   # guest: only light+switch in conftest default
    assert reply == "Okay, kitchen light turned on."
    reply = intents.try_handle("set the air conditioner to 24 degrees", "Guest")
    assert reply == "Sorry, I'm not allowed to do that for you."


def test_home_assistant_down_is_spoken_not_crashed(make_cfg):
    import requests
    cfg = make_cfg({"home_assistant.use_areas": False})
    ha = HomeAssistant(cfg)
    def boom(*a, **k): raise requests.ConnectionError("down")
    ha.session.request = boom
    intents = LocalIntents(Brain(cfg, ha, NoVision(), ActionGuard(cfg)), cfg)
    assert intents.try_handle("turn on the kitchen light", "samm") == "I can't reach Home Assistant right now."


def test_time_and_disable(world, make_cfg):
    intents, _, brain = world
    assert intents.try_handle("what time is it", "samm").startswith("It's ")
    intents.enabled = False
    assert intents.try_handle("what time is it", "samm") is None


class StubBrain:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def execute_tool(self, name, args, person, permissions):
        self.calls.append((name, args, person))
        return self.result

    def remember_turn(self, *a, **kw):
        pass


def test_read_it_for_me_fast_path(make_cfg):
    brain = StubBrain({"ok": True, "content": "The research said: cats are great."})
    intents = LocalIntents(brain, make_cfg())
    assert intents.try_handle("Can you read it for me?", "samm") == "The research said: cats are great."
    assert brain.calls == [("read_last", {}, "samm")]


def test_list_backups_fast_path(make_cfg):
    brain = StubBrain({"ok": True, "backups": [{"id": "1", "name": "notes.txt", "when": "today"}]})
    intents = LocalIntents(brain, make_cfg())
    reply = intents.try_handle("what backups can I restore?", "samm")
    assert "notes.txt" in reply and "Which one" in reply
    assert brain.calls == [("list_backups", {}, "samm")]
