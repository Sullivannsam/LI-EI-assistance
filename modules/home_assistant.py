"""Home Assistant REST API client and device discovery."""

from __future__ import annotations

import time
from typing import Any, TYPE_CHECKING

import requests

if TYPE_CHECKING:
    from .config import Config

COLOR_NAMES: dict[str, list[int]] = {
    "red": [255, 0, 0],
    "green": [0, 255, 0],
    "blue": [0, 0, 255],
    "white": [255, 255, 255],
    "warm": [255, 160, 80],
    "cool": [160, 200, 255],
    "yellow": [255, 255, 0],
    "purple": [160, 0, 255],
    "orange": [255, 128, 0],
}


class HomeAssistantError(RuntimeError):
    pass


class HomeAssistant:
    def __init__(self, cfg: "Config") -> None:
        self.cfg = cfg
        self.base_url = str(cfg.get("home_assistant.url", "http://homeassistant.local:8123")).rstrip("/")
        self.token = str(cfg.get("home_assistant.token", ""))
        self.timeout = float(cfg.get("home_assistant.timeout", 10))
        self.verify_ssl = bool(cfg.get("home_assistant.verify_ssl", True))
        self.cache_seconds = float(cfg.get("home_assistant.device_cache_seconds", 60))
        self._cache: tuple[float, list[dict[str, Any]]] | None = None

    # ---------- transport ----------

    def _request(
        self, method: str, path: str, *, params: dict | None = None,
        json_body: dict | None = None, raw: bool = False,
    ) -> requests.Response:
        if not self.token:
            raise HomeAssistantError(
                "Home Assistant token is empty. Put HA_TOKEN in .env "
                "(see .env.example and SETUP.md)."
            )
        response = requests.request(
            method,
            f"{self.base_url}{path}",
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
            params=params,
            json=json_body,
            timeout=self.timeout,
            verify=self.verify_ssl,
        )
        if not response.ok:
            raise HomeAssistantError(
                f"Home Assistant {method} {path} failed: "
                f"{response.status_code} {response.text[:300]}"
            )
        return response

    # ---------- discovery ----------

    def get_states(self, force: bool = False) -> list[dict[str, Any]]:
        """Fetch all entity states (this is how the brain learns what exists)."""
        if not force and self._cache:
            fetched_at, states = self._cache
            if time.monotonic() - fetched_at < self.cache_seconds:
                return states
        data = self._request("GET", "/api/states").json()
        states = [
            {
                "entity_id": item.get("entity_id", ""),
                "state": item.get("state", ""),
                "name": item.get("attributes", {}).get("friendly_name", ""),
                "attributes": {
                    key: value
                    for key, value in item.get("attributes", {}).items()
                    if key in {
                        "brightness", "rgb_color", "current_temperature",
                        "temperature", "hvac_mode", "hvac_modes",
                        "device_class", "unit_of_measurement", "supported_features",
                    }
                },
            }
            for item in data
            if isinstance(item, dict) and item.get("entity_id")
        ]
        self._cache = (time.monotonic(), states)
        return states

    def device_summary(self, force: bool = False) -> str:
        """Compact device list for the brain's system prompt."""
        states = self.get_states(force=force)
        grouped: dict[str, list[str]] = {}
        for item in states:
            domain = item["entity_id"].split(".")[0]
            label = f"{item['entity_id']} ({item['name'] or 'no name'}) = {item['state']}"
            grouped.setdefault(domain, []).append(label)
        if not grouped:
            return "No devices discovered."
        lines = []
        for domain in sorted(grouped):
            lines.append(f"[{domain}]")
            lines.extend(f"  - {entry}" for entry in grouped[domain][:60])
        return "\n".join(lines)

    def find_entity(self, phrase: str) -> str | None:
        """Best-effort name/entity lookup from a user phrase."""
        phrase = phrase.lower().strip()
        for item in self.get_states():
            entity = item["entity_id"]
            name = item["name"].lower()
            if phrase == entity.lower() or phrase == name:
                return entity
        for item in self.get_states():
            entity = item["entity_id"]
            name = item["name"].lower()
            words = [w for w in phrase.split() if len(w) > 2]
            if words and any(w in name or w in entity for w in words):
                return entity
        return None

    def get_state(self, entity_id: str) -> dict[str, Any]:
        for item in self.get_states(force=True):
            if item["entity_id"] == entity_id:
                return item
        raise HomeAssistantError(f"Unknown entity: {entity_id}")

    # ---------- control ----------

    def call_service(
        self, domain: str, service: str, entity_id: str | None = None, **data: Any
    ) -> dict[str, Any]:
        payload = dict(data)
        if entity_id:
            payload["entity_id"] = entity_id
        response = self._request(
            "POST", f"/api/services/{domain}/{service}", json_body=payload
        )
        result = response.json()
        self._cache = None
        return result if isinstance(result, list) else {"result": result}

    def control_light(
        self,
        entity_id: str,
        action: str = "toggle",
        brightness: int | None = None,
        color: str | None = None,
    ) -> dict[str, Any]:
        action = action.lower()
        if action in {"on", "off", "toggle"}:
            service = f"turn_{action}"
        else:
            raise HomeAssistantError(f"Unsupported light action: {action}")
        data: dict[str, Any] = {}
        if brightness is not None:
            data["brightness"] = max(0, min(255, int(brightness)))
        if color:
            rgb = COLOR_NAMES.get(color.lower())
            if rgb:
                data["rgb_color"] = rgb
            elif "," in color:
                try:
                    data["rgb_color"] = [int(part) for part in color.split(",")[:3]]
                except ValueError as exc:
                    raise HomeAssistantError(f"Bad color value: {color}") from exc
            else:
                data["color_name"] = color
        return self.call_service("light", service, entity_id, **data)

    def control_climate(
        self,
        entity_id: str,
        action: str = "toggle",
        temperature: float | None = None,
        hvac_mode: str | None = None,
    ) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        if action.lower() in {"on", "off"}:
            results.append(
                self.call_service("climate", f"turn_{action.lower()}", entity_id)
            )
        if temperature is not None:
            results.append(
                self.call_service(
                    "climate", "set_temperature", entity_id, temperature=float(temperature)
                )
            )
        if hvac_mode:
            results.append(
                self.call_service("climate", "set_hvac_mode", entity_id, hvac_mode=hvac_mode)
            )
        if not results:
            raise HomeAssistantError(f"Unsupported climate action: {action}")
        return {"results": results}

    def control_switch(self, entity_id: str, action: str = "toggle") -> dict[str, Any]:
        action = action.lower()
        if action not in {"on", "off", "toggle"}:
            raise HomeAssistantError(f"Unsupported switch action: {action}")
        return self.call_service("switch", f"turn_{action}", entity_id)

    def activate_scene(self, entity_id: str) -> dict[str, Any]:
        return self.call_service("scene", "turn_on", entity_id)

    # ---------- cameras ----------

    def camera_snapshot(self, entity_id: str) -> bytes:
        if not self.token:
            raise HomeAssistantError("Home Assistant token is empty (HA_TOKEN in .env).")
        response = requests.get(
            f"{self.base_url}/api/camera_proxy/{entity_id}",
            headers={"Authorization": f"Bearer {self.token}"},
            timeout=self.timeout,
            verify=self.verify_ssl,
        )
        if not response.ok:
            raise HomeAssistantError(
                f"Camera snapshot failed: {response.status_code} {response.text[:200]}"
            )
        return response.content
