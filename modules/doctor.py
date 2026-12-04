"""`python main.py --doctor`: check everything and say exactly what to fix.

Each check is independent and never raises: a broken camera must not stop the
report about the microphone. Returns a process exit code (0 = all good).
"""

from __future__ import annotations

import importlib
import os
import sys
from typing import Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"


def _module(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception:  # noqa: BLE001
        return False


def check_config(cfg: "Config") -> list[tuple[str, str, str]]:
    results = [(OK, "config.yaml", "loaded")]
    for warning in cfg.validate():
        results.append((WARN, "config", warning))
    return results


def check_python(_: "Config") -> list[tuple[str, str, str]]:
    ver = sys.version_info
    if ver < (3, 10):
        return [(FAIL, "python", f"{ver.major}.{ver.minor} is too old; use Python 3.11")]
    return [(OK, "python", f"{ver.major}.{ver.minor}.{ver.micro}")]


def check_packages(_: "Config") -> list[tuple[str, str, str]]:
    needed = {
        "numpy": "numpy", "yaml": "pyyaml", "dotenv": "python-dotenv", "requests": "requests",
        "cryptography": "cryptography", "anthropic": "anthropic", "sounddevice": "sounddevice",
        "faster_whisper": "faster-whisper", "openwakeword": "openwakeword", "piper": "piper-tts",
        "pygame": "pygame", "cv2": "opencv-python", "insightface": "insightface",
    }
    out = []
    for module, package in needed.items():
        out.append((OK, f"package {package}", "installed") if _module(module)
                   else (FAIL, f"package {package}", f"missing -> pip install {package}"))
    for module, package, why in (
        ("webrtcvad", "webrtcvad-wheels", "better speech detection (optional)"),
        ("keyring", "keyring", "keeps the face-vault key in the OS keyring (optional)"),
    ):
        if not _module(module):
            out.append((WARN, f"package {package}", f"not installed: {why}"))
    return out


def check_audio(cfg: "Config") -> list[tuple[str, str, str]]:
    try:
        import sounddevice as sd

        devices = sd.query_devices()
        inputs = [d for d in devices if d.get("max_input_channels", 0) > 0]
        outputs = [d for d in devices if d.get("max_output_channels", 0) > 0]
    except Exception as exc:  # noqa: BLE001
        return [(FAIL, "audio", f"cannot query audio devices: {exc}")]
    out = [
        (OK, "microphone", f"{len(inputs)} input device(s)") if inputs
        else (FAIL, "microphone", "no input device found"),
        (OK, "speaker", f"{len(outputs)} output device(s)") if outputs
        else (FAIL, "speaker", "no output device found"),
    ]
    if inputs:
        try:
            from .audio import MicStream, rms_int16
            import time

            mic = MicStream(cfg).start()
            sub = mic.subscribe(maxsize=40)
            time.sleep(1.0)
            levels = []
            while True:
                chunk = sub.get(timeout=0.05)
                if chunk is None:
                    break
                levels.append(rms_int16(chunk))
            mic.stop()
            if not levels:
                out.append((FAIL, "mic stream", "opened but delivered no audio"))
            elif max(levels) < 0.0005:
                out.append((WARN, "mic level", "almost silent: check mute / OS permission / volume"))
            else:
                out.append((OK, "mic stream", f"delivering audio (peak {max(levels):.3f})"))
        except Exception as exc:  # noqa: BLE001
            out.append((FAIL, "mic stream", str(exc)))
    return out


def check_wake(cfg: "Config") -> list[tuple[str, str, str]]:
    try:
        from .audio import WakeWordListener

        WakeWordListener(cfg).preload()
        models = ", ".join(cfg.get("audio.wake_models", []))
        return [(OK, "wake word", f"model(s) loaded: {models}")]
    except Exception as exc:  # noqa: BLE001
        return [(FAIL, "wake word", f"{exc}")]


def check_tts(cfg: "Config") -> list[tuple[str, str, str]]:
    from .tts import TTS

    tts = TTS(cfg)
    out = []
    # Piper is always checked: it is the voice, or the fallback when ElevenLabs is down.
    spec = tts.voice_spec if tts.engine == "piper" else {"model_path": tts._default_piper_model()}
    model = str(spec.get("model_path") or tts._default_piper_model())
    path = cfg.path(model)
    if path.exists():
        try:
            tts._piper_voice(model)
            out.append((OK, "piper voice", path.name))
        except Exception as exc:  # noqa: BLE001
            out.append((FAIL, "piper voice", f"{path.name} would not load: {exc}"))
    else:
        out.append((FAIL, "piper voice", f"{path} not found -> python scripts/setup_models.py"))
    if tts.engine == "elevenlabs":
        out.append((OK, "elevenlabs", "key set") if os.getenv("ELEVENLABS_API_KEY")
                   else (WARN, "elevenlabs", "ELEVENLABS_API_KEY empty; will use Piper"))
    return out


def check_stt(cfg: "Config") -> list[tuple[str, str, str]]:
    try:
        from .stt import STT

        stt = STT(cfg)
        stt._load()
        return [(OK, "speech recognition", f"whisper {stt.size} loaded")]
    except Exception as exc:  # noqa: BLE001
        return [(FAIL, "speech recognition", str(exc))]


def check_brain(cfg: "Config") -> list[tuple[str, str, str]]:
    backend = str(cfg.get("brain.backend", "anthropic")).lower()
    out = []
    if backend == "anthropic":
        if not os.getenv("ANTHROPIC_API_KEY"):
            return [(FAIL, "brain", "ANTHROPIC_API_KEY is empty (.env)")]
        try:
            from .llm import anthropic_client

            model = str(cfg.get("brain.anthropic.model", "claude-sonnet-5-5"))
            client = anthropic_client(cfg)
            client.messages.create(model=model, max_tokens=8, messages=[{"role": "user", "content": "Say ok"}])
            out.append((OK, "brain", f"Claude answered ({model})"))
        except Exception as exc:  # noqa: BLE001
            out.append((FAIL, "brain", f"{exc.__class__.__name__}: {exc}"))
    else:
        import requests

        host = str(cfg.get("brain.ollama.host", "http://127.0.0.1:11434")).rstrip("/")
        try:
            tags = requests.get(f"{host}/api/tags", timeout=5).json()
            names = [m.get("name") for m in tags.get("models", [])]
            model = str(cfg.get("brain.ollama.model"))
            out.append((OK, "brain", f"Ollama up, model {model} present") if model in names
                       else (WARN, "brain", f"Ollama up but model {model} not found (have: {names[:5]})"))
        except Exception as exc:  # noqa: BLE001
            out.append((FAIL, "brain", f"Ollama not reachable at {host}: {exc}"))
    fb = cfg.get("brain.fallback_backend")
    out.append((OK, "fallback", f"{fb} configured") if fb else (WARN, "fallback", "none: no brain when the internet is down"))
    return out


def check_ha(cfg: "Config") -> list[tuple[str, str, str]]:
    from .home_assistant import HomeAssistant

    ha = HomeAssistant(cfg)
    if not ha.token:
        return [(FAIL, "home assistant", "HA_TOKEN is empty (.env)")]
    try:
        ha.ping()
        states = ha.get_states(force=True)
    except Exception as exc:  # noqa: BLE001
        return [(FAIL, "home assistant", f"{exc}")]
    domains = {}
    for s in states:
        domains[s["entity_id"].split(".")[0]] = domains.get(s["entity_id"].split(".")[0], 0) + 1
    controllable = {d: n for d, n in domains.items() if d in ha.prompt_domains}
    return [(OK, "home assistant", f"{len(states)} entities; controllable: {controllable}")]


def check_face(cfg: "Config") -> list[tuple[str, str, str]]:
    if not cfg.get("face.enabled", True):
        return [(WARN, "face", "disabled in config")]
    try:
        from .face import FaceVault

        vault = FaceVault(cfg)
    except Exception as exc:  # noqa: BLE001
        return [(FAIL, "face", str(exc))]
    if vault.load_error:
        return [(FAIL, "face vault", vault.load_error)]
    out = [(OK, "face vault", f"{len(vault.people)} enrolled; key in {vault.key_source}")]
    if vault.key_source == "file":
        out.append((WARN, "face key", "key file is next to the vault; install 'keyring' or set FACE_VAULT_KEY"))
    if not vault.people:
        out.append((WARN, "face", "nobody enrolled -> python scripts/enroll_face.py <name>"))
    owners = cfg.get("security.owners", []) or []
    missing = [o for o in owners if o not in vault.people]
    if missing and vault.people:
        out.append((WARN, "owners", f"security.owners lists {missing} but they are not enrolled"))
    return out


CHECKS: list[tuple[str, Callable[["Config"], list[tuple[str, str, str]]]]] = [
    ("Python", check_python), ("Config", check_config), ("Packages", check_packages),
    ("Audio", check_audio), ("Wake word", check_wake), ("Voice", check_tts),
    ("Speech recognition", check_stt), ("Brain", check_brain),
    ("Home Assistant", check_ha), ("Face", check_face),
]


def run_doctor(cfg: "Config", checks: list[Any] | None = None) -> int:
    fails = warns = 0
    print("Li Ei Home - setup check\n")
    for title, fn in (checks or CHECKS):
        print(f"[{title}]")
        try:
            rows = fn(cfg)
        except Exception as exc:  # noqa: BLE001 - a check must never crash the report
            rows = [(FAIL, title.lower(), f"check crashed: {exc.__class__.__name__}: {exc}")]
        for status, name, detail in rows:
            print(f"  {status}  {name}: {detail}")
            fails += status == FAIL
            warns += status == WARN
    print(f"\n{fails} problem(s), {warns} warning(s).")
    if fails:
        print("Fix the FAIL lines first, then run `python main.py --doctor` again.")
    return 1 if fails else 0
