"""Local fast path for simple, unambiguous voice commands.

"Turn on the kitchen light" does not need a round-trip to a cloud model: it is
slower (1-3 s), costs money, and fails when the internet is down. This module
recognises a small set of simple commands with strict patterns and runs them
through the SAME tool/permission/confirmation path the model uses
(``Brain.execute_tool``), so nothing about security changes.

It is deliberately conservative. Anything that is not an exact, unambiguous
match - several commands in one sentence, a name that matches two devices, an
unknown device - returns ``None`` and the language model handles it.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any, TYPE_CHECKING

from .home_assistant import HomeAssistantError, HomeAssistantUnavailable

if TYPE_CHECKING:
    from .brain import Brain
    from .config import Config

log = logging.getLogger("li_ei_home.intents")

_FILLER = re.compile(r"^(?:(?:hey|ok|okay) )?(?:li ei |lee eye |li-ei )?(?:please |can you |could you |would you )+", re.I)
_MULTI = re.compile(r"\b(?:and|then|also|but|or|while|if|when|because)\b|[,;]")

ON_OFF_A = re.compile(r"^(?:turn|switch) (?P<state>on|off) (?:the )?(?P<name>[a-z0-9' ]+)$")
ON_OFF_B = re.compile(r"^(?:turn|switch) (?:the )?(?P<name>[a-z0-9' ]+?) (?P<state>on|off)$")
BRIGHT = re.compile(r"^(?:set|change|dim|brighten) (?:the )?(?P<name>[a-z0-9' ]+?)(?: brightness)? to (?P<n>\d{1,3}) ?(?:percent|%)$")
TEMP = re.compile(r"^(?:set|change) (?:the )?(?P<name>[a-z0-9' ]*?)(?: temperature)? to (?P<n>\d{2}(?:\.\d)?)(?: degrees?)?$")
TIME = re.compile(r"^what(?:'s| is) the time(?: now)?$|^what time is it(?: now)?$")
READ_IT = re.compile(r"^read (?:it|that|this)(?: (?:for|to) me| out loud| aloud)?$")
OPEN_IT = re.compile(
    r"^open (?:it|that|this|the link|the url)(?: (?:for me|in (?:the )?browser))?$"
)
OPEN_APP = re.compile(r"^open (?:the |a )?(?P<name>[a-z0-9][a-z0-9 ._+-]{0,60})$")
RESTORE_LIST = re.compile(
    r"^(?:what|which) (?:files?|backups?|things?) (?:can|could|do|may) i restore$"
    r"|^list (?:my )?backups?$|^show (?:me )?(?:my )?backups?$"
)

_LIGHT_WORDS = {"light", "lights", "lamp", "lamps"}
_SWITCH_WORDS = {"fan", "plug", "socket", "outlet", "switch", "heater", "kettle"}
_AC_ALIASES = re.compile(r"\b(?:air conditioner|air conditioning|aircon|a c)\b")


def normalise(text: str) -> str:
    t = text.strip().lower().replace("\u2019", "'")
    t = re.sub(r"[.!?]+$", "", t)
    t = re.sub(r"\s+", " ", t)
    t = _FILLER.sub("", t)
    t = re.sub(r" please$", "", t)
    return t.strip()


class LocalIntents:
    def __init__(self, brain: "Brain", cfg: "Config") -> None:
        self.brain = brain
        self.enabled = bool(cfg.get("brain.local_intents", True))

    # ---------- public ----------

    def try_handle(self, text: str, person: str, permissions: dict[str, Any] | None = None) -> str | None:
        """Return the spoken reply if handled locally, else None (use the LLM)."""
        if not self.enabled:
            return None
        t = normalise(text)
        if not t or _MULTI.search(t):
            return None
        try:
            reply = self._dispatch(t, person)
        except HomeAssistantUnavailable as exc:
            log.warning("Home Assistant unreachable: %s", exc)
            reply = "I can't reach Home Assistant right now."
        except HomeAssistantError as exc:  # e.g. missing token: let the model explain it
            log.warning("Local intent skipped (%s)", exc)
            return None
        except Exception:  # noqa: BLE001 - never let the fast path break a conversation
            log.exception("Local intent failed; falling back to the language model")
            return None
        if reply:
            self.brain.remember_turn(text, reply)
        return reply

    # ---------- matching ----------

    def _dispatch(self, t: str, person: str) -> str | None:
        if TIME.match(t):
            return datetime.now().strftime("It's %I:%M %p.").replace("It's 0", "It's ")

        if READ_IT.match(t):
            result = self.brain.execute_tool("read_last", {}, person, {})
            if result.get("ok") and result.get("content"):
                return str(result["content"])
            return None

        if OPEN_IT.match(t):
            # The user's "open it for me" is the confirmation for a link we just found.
            result = self.brain.execute_tool("open_last", {"confirmed": True}, person, {})
            return str(result.get("message", "Opened it.")) if result.get("ok") else None

        m = OPEN_APP.match(t)
        if m:
            name = m["name"].strip()
            result = self.brain.execute_tool("open_app", {"name": name}, person, {})
            return str(result.get("message", f"Opened {name}.")) if result.get("ok") else None

        if RESTORE_LIST.match(t):
            result = self.brain.execute_tool("list_backups", {}, person, {})
            if not result.get("ok"):
                return None
            items = result.get("backups", [])
            if not items:
                return "I have no backups yet, so there is nothing to restore."
            words = ", ".join(
                f"{i['id']}: {i['name']} from {i['when']}" for i in items[:8]
            )
            return f"I have these backups: {words}. Which one should I restore?"

        m = ON_OFF_A.match(t) or ON_OFF_B.match(t)
        if m:
            return self._on_off(m["name"].strip(), m["state"], person)

        m = BRIGHT.match(t)
        if m:
            pct = int(m["n"])
            if 0 <= pct <= 100:
                return self._brightness(m["name"].strip(), pct, person)
            return None

        m = TEMP.match(t)
        if m:
            return self._temperature(m["name"].strip(), float(m["n"]), person)
        return None

    def _domains_for(self, name: str) -> list[str]:
        words = set(name.split())
        if _AC_ALIASES.search(name) or "ac" in words:
            return ["climate"]
        if words & _LIGHT_WORDS:
            return ["light"]
        if words & _SWITCH_WORDS:
            return ["switch"]
        return ["light", "switch"]  # bare name like "kitchen": must resolve uniquely

    def _resolve_one(self, name: str, domains: list[str]) -> tuple[str, str] | None:
        """(domain, entity_id) if EXACTLY one device matches across domains."""
        hits: list[tuple[str, str]] = []
        for domain in domains:
            res = self.brain.ha.resolve_entity(name, domain)
            if res.entity_id:
                hits.append((domain, res.entity_id))
            elif res.ambiguous:
                return None
        return hits[0] if len(hits) == 1 else None

    def _result(self, result: dict[str, Any], ok_text: str) -> str | None:
        if result.get("ok"):
            return ok_text
        error = str(result.get("error", "")).lower()
        if "not allowed" in error:
            return "Sorry, I'm not allowed to do that for you."
        if "too many actions" in error:
            return "I'm slowing down for safety. Please try again in a minute."
        if "home assistant" in error or "not responding" in error:
            return "I can't reach Home Assistant right now."
        return None  # let the language model explain / ask

    def _on_off(self, name: str, state: str, person: str) -> str | None:
        name = _AC_ALIASES.sub("ac", name)
        found = self._resolve_one(name, self._domains_for(name))
        if not found:
            return None
        domain, eid = found
        tool = {"light": "ha_control_light", "switch": "ha_control_switch", "climate": "ha_control_climate"}[domain]
        result = self.brain.execute_tool(tool, {"entity_id": eid, "action": state}, person, {})
        return self._result(result, f"Okay, {name} turned {state}.")

    def _brightness(self, name: str, pct: int, person: str) -> str | None:
        found = self._resolve_one(name, ["light"])
        if not found:
            return None
        _, eid = found
        level = int(pct * 255 / 100 + 0.5)
        result = self.brain.execute_tool(
            "ha_control_light", {"entity_id": eid, "action": "on" if pct else "off", "brightness": level}, person, {}
        )
        return self._result(result, f"Okay, {name} at {pct} percent.")

    def _temperature(self, name: str, value: float, person: str) -> str | None:
        name = _AC_ALIASES.sub("ac", name)
        if name in {"", "the", "temperature", "it"}:
            states = [s["entity_id"] for s in self.brain.ha.get_states() if s["entity_id"].startswith("climate.")]
            if len(states) != 1:
                return None
            eid = states[0]
        else:
            found = self._resolve_one(name, ["climate"])
            if not found:
                return None
            eid = found[1]
        result = self.brain.execute_tool(
            "ha_control_climate", {"entity_id": eid, "action": "on", "temperature": value}, person, {}
        )
        shown = int(value) if value == int(value) else value
        return self._result(result, f"Okay, setting it to {shown} degrees.")
