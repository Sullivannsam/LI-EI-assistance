"""Brain: Claude API or local Ollama, with tool/function calling.

The model never touches Home Assistant directly. It asks for a tool,
ActionGuard checks the person's permissions and confirmation rules, and
only then is the REST call made.
"""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, TYPE_CHECKING

import requests

if TYPE_CHECKING:
    from .config import Config
    from .home_assistant import HomeAssistant
    from .security import ActionGuard
    from .vision import Vision


# ---------- Tool schemas (Anthropic style; converted for Ollama) ----------

TOOLS: list[dict[str, Any]] = [
    {
        "name": "ha_list_devices",
        "description": "List every Home Assistant entity with its id, friendly name and state. Call this before controlling anything if unsure of an entity id.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "ha_control_light",
        "description": "Turn a light on/off/toggle, set brightness 0-255 and/or a color.",
        "input_schema": {
            "type": "object",
            "properties": {
                "entity_id": {"type": "string", "description": "light.xxx id or friendly name"},
                "action": {"type": "string", "enum": ["on", "off", "toggle"], "default": "on"},
                "brightness": {"type": "integer", "minimum": 0, "maximum": 255},
                "color": {"type": "string", "description": "name like red/blue/warm or R,G,B"},
            },
            "required": ["entity_id"],
        },
    },
    {
        "name": "ha_control_climate",
        "description": "Turn an air conditioner/climate entity on or off, set target temperature and HVAC mode.",
        "input_schema": {
            "type": "object",
            "properties": {
                "entity_id": {"type": "string"},
                "action": {"type": "string", "enum": ["on", "off"], "default": "on"},
                "temperature": {"type": "number"},
                "hvac_mode": {"type": "string", "description": "cool, heat, auto, off, fan_only"},
            },
            "required": ["entity_id"],
        },
    },
    {
        "name": "ha_control_switch",
        "description": "Turn a switch on/off/toggle.",
        "input_schema": {
            "type": "object",
            "properties": {
                "entity_id": {"type": "string"},
                "action": {"type": "string", "enum": ["on", "off", "toggle"], "default": "on"},
            },
            "required": ["entity_id"],
        },
    },
    {
        "name": "ha_activate_scene",
        "description": "Activate a Home Assistant scene, e.g. scene.movie_time.",
        "input_schema": {
            "type": "object",
            "properties": {"entity_id": {"type": "string"}},
            "required": ["entity_id"],
        },
    },
    {
        "name": "ha_describe_camera",
        "description": "Take a snapshot from a Home Assistant camera and describe what is visible using a vision model.",
        "input_schema": {
            "type": "object",
            "properties": {
                "entity_id": {"type": "string"},
                "question": {"type": "string", "description": "What to look for in the image"},
            },
            "required": ["entity_id"],
        },
    },
    {
        "name": "remember_fact",
        "description": "Store a short fact locally for later recall.",
        "input_schema": {
            "type": "object",
            "properties": {"fact": {"type": "string"}},
            "required": ["fact"],
        },
    },
    {
        "name": "recall_facts",
        "description": "Search locally stored facts by keyword.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "get_local_time",
        "description": "Return the computer's current local date and time.",
        "input_schema": {"type": "object", "properties": {}},
    },
]


class Brain:
    def __init__(
        self,
        cfg: "Config",
        home_assistant: "HomeAssistant",
        vision: "Vision",
        guard: "ActionGuard",
    ) -> None:
        self.cfg = cfg
        self.ha = home_assistant
        self.vision = vision
        self.guard = guard
        self.backend = str(cfg.get("brain.backend", "anthropic")).lower()
        self.turns = int(cfg.get("brain.memory_turns", 8))
        self.messages: deque[dict[str, Any]] = deque(maxlen=self.turns * 2)
        self.facts_path: Path = cfg.path("data/cache/facts.json")
        self.facts_path.parent.mkdir(parents=True, exist_ok=True)

    # ---------- prompt ----------

    def system_prompt(
        self,
        person: str,
        permissions: dict[str, Any],
        max_words: int | None = None,
    ) -> str:
        try:
            devices = self.ha.device_summary()
        except Exception as exc:  # noqa: BLE001 - brain still works without HA
            devices = f"Device list unavailable: {exc}"
        name = str(self.cfg.get("assistant.name", "Li Ei"))
        limit = int(max_words or self.cfg.get("conversation.max_reply_words", 60))
        return f"""You are {name}, a private personal home assistant running on the user's own computer.
Talk like a friend in a flowing conversation, not like a command prompt. Understand the intent, answer immediately and naturally, and only ask a follow-up when it is truly needed.
Be brief, warm and literal. The user speaks to you out loud, so keep replies under {limit} words.
Use tool calls to control devices; never claim you controlled something unless a tool succeeded.
If you do not know an entity id, call ha_list_devices first.
The person speaking is: {person}.
Their permissions: {json.dumps(permissions, ensure_ascii=False)}.
Do not attempt actions outside those permissions — the runtime will refuse them anyway.
For lock, alarm or camera-disabling actions the runtime will ask for spoken confirmation.
Home Assistant entities currently available:
{devices}
Current local time: {datetime.now().isoformat(timespec='minutes')}
"""

    # ---------- chat loop ----------

    def chat(
        self,
        text: str,
        person: str = "Guest",
        permissions: dict[str, Any] | None = None,
        max_words: int | None = None,
    ) -> str:
        permissions = permissions if permissions is not None else self.guard.permissions_for(person)
        system = self.system_prompt(person, permissions, max_words)
        messages: list[dict[str, Any]] = list(self.messages) + [
            {"role": "user", "content": text}
        ]

        if self.backend == "anthropic":
            answer = self._run_anthropic(system, messages, person, permissions)
        elif self.backend == "ollama":
            answer = self._run_ollama(system, messages, person, permissions)
        else:
            answer = f"Unknown brain backend: {self.backend}"

        self.messages.append({"role": "user", "content": text})
        self.messages.append({"role": "assistant", "content": answer})
        return answer or "(no response)"

    # ---------- Anthropic ----------

    def _run_anthropic(
        self,
        system: str,
        messages: list[dict[str, Any]],
        person: str,
        permissions: dict[str, Any],
    ) -> str:
        import anthropic

        client = anthropic.Anthropic(api_key=self.cfg.require_env("ANTHROPIC_API_KEY"))
        model = str(self.cfg.get("brain.anthropic.model", "claude-3-5-sonnet-20241022"))
        max_tokens = int(self.cfg.get("brain.anthropic.max_tokens", 1024))

        for _ in range(8):  # max tool round-trips per utterance
            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=float(self.cfg.get("brain.temperature", 0.4)),
                system=system,
                tools=TOOLS,
                messages=messages,
            )
            blocks = [_to_dict(block) for block in response.content]
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            calls = [b for b in blocks if b.get("type") == "tool_use"]
            if not calls:
                return text.strip()

            messages.append({"role": "assistant", "content": blocks})
            results = []
            for call in calls:
                result = self.execute_tool(
                    str(call.get("name", "")),
                    call.get("input", {}) or {},
                    person,
                    permissions,
                )
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": call.get("id"),
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
            messages.append({"role": "user", "content": results})
        return "I reached the tool limit; please try again."

    # ---------- Ollama ----------

    def _run_ollama(
        self,
        system: str,
        messages: list[dict[str, Any]],
        person: str,
        permissions: dict[str, Any],
    ) -> str:
        host = str(self.cfg.get("brain.ollama.host", "http://127.0.0.1:11434")).rstrip("/")
        model = str(self.cfg.get("brain.ollama.model", "li-ei:latest"))
        payload_messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        payload_messages.extend(messages)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                },
            }
            for tool in TOOLS
        ]

        for _ in range(8):
            response = requests.post(
                f"{host}/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "messages": payload_messages,
                    "tools": tools,
                    "options": {"temperature": float(self.cfg.get("brain.temperature", 0.4))},
                },
                timeout=600,
            )
            response.raise_for_status()
            message = response.json().get("message", {})
            calls = message.get("tool_calls", []) or []
            content = str(message.get("content", ""))
            if not calls:
                return content.strip()

            payload_messages.append(
                {"role": "assistant", "content": content, "tool_calls": calls}
            )
            for call in calls:
                function = call.get("function", {}) if isinstance(call, dict) else {}
                name = str(function.get("name", ""))
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {}
                result = self.execute_tool(name, arguments, person, permissions)
                payload_messages.append(
                    {"role": "tool", "content": json.dumps(result, ensure_ascii=False)}
                )
        return "I reached the tool limit; please try again."

    # ---------- tool dispatch ----------

    def execute_tool(
        self,
        name: str,
        args: dict[str, Any],
        person: str,
        permissions: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            if name == "ha_list_devices":
                return {"ok": True, "devices": self.ha.device_summary(force=True)}

            if name == "ha_control_light":
                entity = self._resolve(str(args.get("entity_id", "")))
                action = str(args.get("action", "on"))
                ok, reason = self.guard.authorize(
                    person, "light", f"turn_{action}",
                    f"Turn light {entity} {action}",
                )
                if not ok:
                    return {"ok": False, "error": reason}
                result = self.ha.control_light(
                    entity, action, args.get("brightness"), args.get("color")
                )
                return {"ok": True, "result": result}

            if name == "ha_control_climate":
                entity = self._resolve(str(args.get("entity_id", "")))
                action = str(args.get("action", "on"))
                ok, reason = self.guard.authorize(
                    person, "climate", action,
                    f"Set climate {entity} to {action}",
                )
                if not ok:
                    return {"ok": False, "error": reason}
                result = self.ha.control_climate(
                    entity, action, args.get("temperature"), args.get("hvac_mode")
                )
                return {"ok": True, "result": result}

            if name == "ha_control_switch":
                entity = self._resolve(str(args.get("entity_id", "")))
                action = str(args.get("action", "on"))
                ok, reason = self.guard.authorize(
                    person, "switch", f"turn_{action}",
                    f"Turn switch {entity} {action}",
                )
                if not ok:
                    return {"ok": False, "error": reason}
                return {"ok": True, "result": self.ha.control_switch(entity, action)}

            if name == "ha_activate_scene":
                entity = self._resolve(str(args.get("entity_id", "")))
                ok, reason = self.guard.authorize(
                    person, "scene", "turn_on", f"Activate scene {entity}"
                )
                if not ok:
                    return {"ok": False, "error": reason}
                return {"ok": True, "result": self.ha.activate_scene(entity)}

            if name == "ha_describe_camera":
                entity = self._resolve(str(args.get("entity_id", "")))
                ok, reason = self.guard.authorize(
                    person, "camera", "snapshot", f"Look at camera {entity}"
                )
                if not ok:
                    return {"ok": False, "error": reason}
                snapshot = self.ha.camera_snapshot(entity)
                description = self.vision.describe(
                    snapshot,
                    str(args.get("question", "Describe what you see. Be brief and factual.")),
                )
                return {"ok": True, "description": description}

            if name == "remember_fact":
                fact = str(args.get("fact", "")).strip()
                if not fact:
                    return {"ok": False, "error": "Empty fact"}
                facts = self._facts()
                facts.append(fact)
                self.facts_path.write_text(
                    json.dumps(facts[-200:], ensure_ascii=False, indent=2), encoding="utf-8"
                )
                return {"ok": True, "saved": fact}

            if name == "recall_facts":
                query = str(args.get("query", "")).lower()
                matches = [f for f in self._facts() if query in f.lower()]
                return {"ok": True, "facts": matches[:10]}

            if name == "get_local_time":
                return {"ok": True, "time": datetime.now().isoformat(timespec="seconds")}

            return {"ok": False, "error": f"Unknown tool: {name}"}
        except Exception as exc:  # noqa: BLE001 - tool errors go back to the model
            return {"ok": False, "error": str(exc)}

    # ---------- helpers ----------

    def _resolve(self, value: str) -> str:
        return self.ha.find_entity(value) or value

    def _facts(self) -> list[str]:
        if not self.facts_path.exists():
            return []
        try:
            data = json.loads(self.facts_path.read_text(encoding="utf-8"))
            return [str(item) for item in data] if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []


def _to_dict(block: Any) -> dict[str, Any]:
    """Convert an Anthropic content block into a plain dict."""
    if isinstance(block, dict):
        return block
    if hasattr(block, "model_dump"):
        return dict(block.model_dump())
    if hasattr(block, "__dict__"):
        return dict(vars(block))
    return {"type": getattr(block, "type", "text"), "text": str(block)}
