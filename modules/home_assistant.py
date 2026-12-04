"""Home Assistant REST API client and device discovery.

Stability features
------------------
* one pooled HTTP session with automatic retry on connection errors
* circuit breaker: if Home Assistant is down, fail instantly for 30 s
  instead of making the user wait for a 10 s timeout on every sentence
* stale-cache fallback: if a refresh fails, the last known device list is used
* every entity id / service name is validated before it goes into a URL
* fuzzy name matching is domain-aware and REFUSES to guess when ambiguous
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .resilience import CircuitBreaker

if TYPE_CHECKING:
    from .config import Config

log = logging.getLogger("li_ei_home.ha")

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

ENTITY_RE = re.compile(r"^[a-z0-9_]+\.[a-z0-9_]+$")
SLUG_RE = re.compile(r"^[a-z0-9_]+$")

# Services that can run arbitrary code or reconfigure the system. The model may
# never call these, whatever the permission config says.
BLOCKED_DOMAINS = frozenset({
    "shell_command", "python_script", "pyscript", "script", "automation",
    "hassio", "homeassistant", "rest_command", "persistent_notification",
    "system_log", "logger", "recorder", "backup", "update", "button",
})

DEFAULT_PROMPT_DOMAINS = [
    "light", "switch", "climate", "scene", "lock", "cover", "fan",
    "media_player", "camera", "alarm_control_panel", "vacuum", "humidifier",
]

STOPWORDS = frozenset({
    "the", "a", "an", "my", "in", "on", "of", "to", "at", "please", "all",
    "light", "lights", "lamp", "switch", "turn", "set",
})


class HomeAssistantError(RuntimeError):
    pass


class HomeAssistantUnavailable(HomeAssistantError):
    """Home Assistant could not be reached (network down, 5xx, circuit open)."""


def clean_label(text: Any, limit: int = 60) -> str:
    """Make a device name safe to paste into an LLM prompt.

    Friendly names are user-editable text (and some integrations take them from
    the network), so strip control characters and newlines and cap the length:
    a name must never be able to carry instructions to the model.
    """
    value = re.sub(r"[\x00-\x1f\x7f`<>{}\[\]]", " ", str(text or ""))
    value = re.sub(r"\s+", " ", value).strip()
    return value[:limit]


def _tokens(text: str) -> list[str]:
    out = []
    for word in re.findall(r"[a-z0-9]+", text.lower().replace("_", " ")):
        if len(word) > 3 and word.endswith("s"):
            word = word[:-1]
        out.append(word)
    return out


@dataclass
class Resolution:
    entity_id: str | None
    candidates: list[str] = field(default_factory=list)  # filled when ambiguous

    @property
    def ambiguous(self) -> bool:
        return self.entity_id is None and len(self.candidates) > 1


class HomeAssistant:
    def __init__(self, cfg: "Config") -> None:
        self.cfg = cfg
        self.base_url = str(cfg.get("home_assistant.url", "http://homeassistant.local:8123")).rstrip("/")
        self.token = str(cfg.get("home_assistant.token", ""))
        self.timeout = float(cfg.get("home_assistant.timeout", 10))
        self.verify_ssl = bool(cfg.get("home_assistant.verify_ssl", True))
        self.cache_seconds = float(cfg.get("home_assistant.device_cache_seconds", 60))
        self.prompt_domains = list(cfg.get("home_assistant.prompt_domains", DEFAULT_PROMPT_DOMAINS))
        self.use_areas = bool(cfg.get("home_assistant.use_areas", True))
        self._cache: tuple[float, list[dict[str, Any]]] | None = None
        self._areas: tuple[float, dict[str, str]] | None = None
        self.breaker = CircuitBreaker(
            "Home Assistant",
            failure_threshold=int(cfg.get("home_assistant.breaker_failures", 3)),
            reset_seconds=float(cfg.get("home_assistant.breaker_reset_seconds", 30)),
        )
        self.session = requests.Session()
        retry = Retry(
            total=3, connect=3, read=2, status=2, backoff_factor=0.3,
            status_forcelist=(502, 503, 504), allowed_methods=frozenset(["GET"]),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=2, pool_maxsize=4)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    # ---------- transport ----------

    @property
    def available(self) -> bool:
        return bool(self.token) and not self.breaker.is_open

    def _request(
        self, method: str, path: str, *, params: dict | None = None,
        json_body: dict | None = None, text: bool = False,
    ) -> requests.Response:
        if not self.token:
            raise HomeAssistantError(
                "Home Assistant token is empty. Put HA_TOKEN in .env (see SETUP.md)."
            )
        if self.breaker.is_open:
            raise HomeAssistantUnavailable(
                "Home Assistant is not responding; I'll retry in a moment."
            )
        try:
            response = self.session.request(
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
        except requests.RequestException as exc:
            self.breaker.record_failure()
            raise HomeAssistantUnavailable(f"Cannot reach Home Assistant: {exc}") from exc
        if response.status_code >= 500:
            self.breaker.record_failure()
            raise HomeAssistantUnavailable(f"Home Assistant error {response.status_code}")
        self.breaker.record_success()  # it answered, so it is alive
        if response.status_code == 401:
            raise HomeAssistantError("Home Assistant rejected the access token (401). Make a new one.")
        if not response.ok:
            raise HomeAssistantError(
                f"Home Assistant {method} {path} failed: {response.status_code} {response.text[:300]}"
            )
        return response

    def ping(self) -> bool:
        self._request("GET", "/api/")
        return True

    # ---------- discovery ----------

    def get_states(self, force: bool = False) -> list[dict[str, Any]]:
        """All entity states. Falls back to the last good list if HA is down."""
        if not force and self._cache:
            fetched_at, states = self._cache
            if time.monotonic() - fetched_at < self.cache_seconds:
                return states
        try:
            data = self._request("GET", "/api/states").json()
        except HomeAssistantUnavailable:
            if self._cache:
                log.warning("Home Assistant unreachable; using cached device list")
                return self._cache[1]
            raise
        states = [
            {
                "entity_id": item.get("entity_id", ""),
                "state": item.get("state", ""),
                "name": clean_label(item.get("attributes", {}).get("friendly_name", "")),
                "attributes": {
                    key: value
                    for key, value in item.get("attributes", {}).items()
                    if key in {
                        "brightness", "rgb_color", "current_temperature",
                        "temperature", "hvac_mode", "hvac_modes", "hvac_action",
                        "device_class", "unit_of_measurement", "supported_features",
                        "current_position", "volume_level", "media_title",
                    }
                },
            }
            for item in data
            if isinstance(item, dict) and ENTITY_RE.match(str(item.get("entity_id", "")))
        ]
        self._cache = (time.monotonic(), states)
        return states

    def get_areas(self) -> dict[str, str]:
        """entity_id -> area name (best effort; empty if HA does not answer)."""
        if not self.use_areas:
            return {}
        if self._areas and time.monotonic() - self._areas[0] < 600:
            return self._areas[1]
        template = (
            "{% for s in states %}{% set a = area_name(s.entity_id) %}"
            "{% if a %}{{ s.entity_id }}|{{ a }}\n{% endif %}{% endfor %}"
        )
        try:
            body = self._request("POST", "/api/template", json_body={"template": template}).text
        except HomeAssistantError as exc:
            log.debug("Area lookup skipped: %s", exc)
            return self._areas[1] if self._areas else {}
        areas: dict[str, str] = {}
        for line in body.splitlines():
            entity, _, area = line.partition("|")
            if ENTITY_RE.match(entity.strip()) and area.strip():
                areas[entity.strip()] = clean_label(area)
        self._areas = (time.monotonic(), areas)
        return areas

    def device_summary(self, force: bool = False) -> str:
        """Compact device list for the brain's system prompt.

        States are deliberately NOT included: they change constantly, which
        would defeat prompt caching and bloat every request. The model asks
        for a live state with the ha_get_state tool instead.
        """
        states = self.get_states(force=force)
        areas = self.get_areas()
        grouped: dict[str, list[str]] = {}
        for item in states:
            domain = item["entity_id"].split(".")[0]
            if self.prompt_domains and domain not in self.prompt_domains:
                continue
            label = f"{item['entity_id']} ({item['name'] or 'no name'})"
            area = areas.get(item["entity_id"])
            if area:
                label += f" in {area}"
            grouped.setdefault(domain, []).append(label)
        if not grouped:
            return "No devices discovered."
        lines = []
        for domain in sorted(grouped):
            lines.append(f"[{domain}]")
            lines.extend(f"  - {entry}" for entry in sorted(grouped[domain])[:80])
        return "\n".join(lines)

    # ---------- name resolution ----------

    def resolve_entity(self, phrase: str, domain: str | None = None) -> Resolution:
        """Map a spoken phrase or id to ONE entity, or report the candidates."""
        phrase = (phrase or "").strip()
        if not phrase:
            return Resolution(None)
        states = self.get_states()
        by_id = {s["entity_id"]: s for s in states}
        lowered = phrase.lower()
        if lowered in by_id:
            return Resolution(lowered)
        if ENTITY_RE.match(lowered):
            return Resolution(None)  # looks like an id but does not exist: do not guess

        areas = self.get_areas()
        pool = [
            s for s in states
            if (domain is None or s["entity_id"].startswith(f"{domain}."))
            and (self.prompt_domains == [] or s["entity_id"].split(".")[0] in self.prompt_domains)
        ]
        for s in pool:  # exact friendly-name match wins outright
            if s["name"] and s["name"].lower() == lowered:
                return Resolution(s["entity_id"])

        wanted = [t for t in _tokens(phrase) if t not in STOPWORDS]
        if not wanted:  # e.g. just "the light": only OK if there is exactly one
            return Resolution(pool[0]["entity_id"]) if len(pool) == 1 else Resolution(
                None, [s["entity_id"] for s in pool][:6]
            )
        scored: list[tuple[int, str]] = []
        for s in pool:
            have = set(_tokens(s["name"])) | set(_tokens(areas.get(s["entity_id"], "")))
            have |= set(_tokens(s["entity_id"].split(".", 1)[1]))
            if all(t in have for t in wanted):
                extra = len(have) - len(wanted)  # fewer unmatched words = closer match
                scored.append((extra, s["entity_id"]))
        if not scored:
            return Resolution(None)
        scored.sort()
        best = [eid for extra, eid in scored if extra == scored[0][0]]
        if len(best) == 1:
            return Resolution(best[0])
        return Resolution(None, best[:6])

    def find_entity(self, phrase: str) -> str | None:
        """Backward-compatible helper: the single best match or None."""
        return self.resolve_entity(phrase).entity_id

    def get_state(self, entity_id: str) -> dict[str, Any]:
        self._check_entity(entity_id)
        data = self._request("GET", f"/api/states/{entity_id}").json()
        attrs = data.get("attributes", {}) if isinstance(data, dict) else {}
        skip = {"entity_picture", "access_token", "icon", "friendly_name"}
        keep_lists = {"rgb_color", "hvac_modes"}
        return {
            "entity_id": entity_id,
            "state": data.get("state"),
            "name": clean_label(attrs.get("friendly_name", "")),
            "attributes": {
                k: v for k, v in attrs.items()
                if k not in skip and (not isinstance(v, (dict, list)) or k in keep_lists)
            },
        }

    # ---------- control ----------

    @staticmethod
    def _check_entity(entity_id: str, domain: str | None = None) -> None:
        if not isinstance(entity_id, str) or not ENTITY_RE.match(entity_id):
            raise HomeAssistantError(f"Invalid entity id: {entity_id!r}")
        if domain and not entity_id.startswith(f"{domain}."):
            raise HomeAssistantError(f"{entity_id} is not a {domain} entity")

    def call_service(
        self, domain: str, service: str, entity_id: str | None = None, **data: Any
    ) -> dict[str, Any]:
        if not SLUG_RE.match(domain) or not SLUG_RE.match(service):
            raise HomeAssistantError(f"Invalid service: {domain}.{service}")
        if domain in BLOCKED_DOMAINS:
            raise HomeAssistantError(f"The {domain} domain cannot be called by the assistant")
        payload = dict(data)
        if entity_id:
            self._check_entity(entity_id)
            payload["entity_id"] = entity_id
        response = self._request("POST", f"/api/services/{domain}/{service}", json_body=payload)
        try:
            result = response.json()
        except ValueError:
            result = []
        self._cache = None
        return result if isinstance(result, list) else {"result": result}

    def control_light(
        self,
        entity_id: str,
        action: str = "toggle",
        brightness: int | None = None,
        color: str | None = None,
    ) -> dict[str, Any]:
        self._check_entity(entity_id, "light")
        action = action.lower()
        if action not in {"on", "off", "toggle"}:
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
                    parts = [max(0, min(255, int(p))) for p in color.split(",")[:3]]
                except ValueError as exc:
                    raise HomeAssistantError(f"Bad color value: {color}") from exc
                if len(parts) != 3:
                    raise HomeAssistantError(f"Bad color value: {color}")
                data["rgb_color"] = parts
            else:
                data["color_name"] = color
        if action == "off":
            data = {}  # extra attributes with turn_off are rejected by some integrations
        return self.call_service("light", f"turn_{action}", entity_id, **data)

    def control_climate(
        self,
        entity_id: str,
        action: str = "toggle",
        temperature: float | None = None,
        hvac_mode: str | None = None,
    ) -> dict[str, Any]:
        self._check_entity(entity_id, "climate")
        results: list[dict[str, Any]] = []
        if action.lower() in {"on", "off"}:
            results.append(self.call_service("climate", f"turn_{action.lower()}", entity_id))
        if temperature is not None:
            t = float(temperature)
            if not 5.0 <= t <= 40.0:  # sanity limit, a mis-heard "240" must not be sent
                raise HomeAssistantError(f"Temperature {t} is outside the safe range 5-40")
            results.append(self.call_service("climate", "set_temperature", entity_id, temperature=t))
        if hvac_mode:
            results.append(self.call_service("climate", "set_hvac_mode", entity_id, hvac_mode=hvac_mode))
        if not results:
            raise HomeAssistantError(f"Unsupported climate action: {action}")
        return {"results": results}

    def control_switch(self, entity_id: str, action: str = "toggle") -> dict[str, Any]:
        self._check_entity(entity_id, "switch")
        action = action.lower()
        if action not in {"on", "off", "toggle"}:
            raise HomeAssistantError(f"Unsupported switch action: {action}")
        return self.call_service("switch", f"turn_{action}", entity_id)

    def activate_scene(self, entity_id: str) -> dict[str, Any]:
        self._check_entity(entity_id, "scene")
        return self.call_service("scene", "turn_on", entity_id)

    # ---------- cameras ----------

    def camera_snapshot(self, entity_id: str) -> bytes:
        self._check_entity(entity_id, "camera")
        return self._request("GET", f"/api/camera_proxy/{entity_id}").content
