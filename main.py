#!/usr/bin/env python3
"""Li Ei Home — continuous, friend-like voice assistant entry point.

Examples:
  python main.py                                  # stay listening like a friend
  python main.py --voice nova                     # swap voice at startup
  python main.py --wake-every-time                # old click/wake-per-turn mode
  python main.py --once                           # one exchange then exit
  python main.py --text "turn on the kitchen light"
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Callable

from modules.audio import BargeInMonitor, Recorder, WakeWordListener
from modules.brain import Brain
from modules.config import load_config
from modules.face import FaceUnavailable, FaceVault, capture_frame
from modules.home_assistant import HomeAssistant
from modules.logger import setup_logger
from modules.security import ActionGuard
from modules.stt import STT
from modules.tts import TTS
from modules.vision import Vision


def build_components(cfg: Any, voice: str | None = None) -> dict[str, Any]:
    logger = setup_logger(cfg)
    recorder = Recorder(cfg)
    stt = STT(cfg)
    tts = TTS(cfg, voice=voice)
    ha = HomeAssistant(cfg)
    vision = Vision(cfg)
    face = FaceVault(cfg)
    guard = ActionGuard(cfg, recorder=recorder, stt=stt, tts=tts)
    brain = Brain(cfg, home_assistant=ha, vision=vision, guard=guard)
    return {
        "cfg": cfg,
        "logger": logger,
        "recorder": recorder,
        "stt": stt,
        "tts": tts,
        "ha": ha,
        "vision": vision,
        "face": face,
        "guard": guard,
        "brain": brain,
    }


def make_speaker(
    cfg: Any, tts: TTS, monitor: BargeInMonitor | None, enabled: bool = True
) -> Callable[[str], None]:
    """Speak with barge-in so the user can interrupt like in a real chat."""
    def speak(text: str) -> None:
        if not enabled or not text or not text.strip():
            return
        use_monitor = bool(cfg.get("conversation.barge_in", True)) and monitor is not None
        if use_monitor:
            monitor.start()
        try:
            tts.speak(text)
        finally:
            if use_monitor and monitor is not None:
                monitor.stop()
    return speak


def identify(face_vault: FaceVault, logger: Any) -> tuple[str, dict[str, Any]]:
    """Identify the speaker from a webcam frame; fail open to Guest."""
    if not face_vault.enabled:
        return "Guest", {}
    try:
        frame = capture_frame(face_vault.camera_index)
        person, permissions = face_vault.recognize(frame)
        logger.info("Identified speaker: %s", person)
        return person, permissions
    except FaceUnavailable as exc:
        logger.warning("Face recognition skipped: %s", exc)
        return "Guest", {}
    except Exception as exc:  # noqa: BLE001 - never block speech over a camera error
        logger.warning("Face recognition failed: %s", exc)
        return "Guest", {}


def handle_utterance(
    text: str,
    components: dict[str, Any],
    speak: Callable[[str], None],
    use_face: bool = True,
) -> str:
    cfg = components["cfg"]
    logger = components["logger"]
    guard = components["guard"]
    if not text.strip():
        return ""

    person, permissions = (
        identify(components["face"], logger)
        if use_face
        else ("Guest", guard.permissions_for("Guest"))
    )

    if person != "Guest" and cfg.get("face.greet_on_recognize", True):
        speak(f"Hello {person}.")

    logger.info("Heard from %s: %s", person, text)
    answer = components["brain"].chat(
        text, person=person, permissions=permissions,
        max_words=int(cfg.get("conversation.max_reply_words", 60)),
    )
    print(f"{cfg.get('assistant.name', 'Li Ei')}: {answer}")
    speak(answer)
    return answer


def is_exit(text: str, cfg: Any) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in cfg.get("conversation.exit_phrases", []))


def main() -> int:
    parser = argparse.ArgumentParser(description="Li Ei Home assistant")
    parser.add_argument("--once", action="store_true", help="exit after one exchange")
    parser.add_argument("--text", type=str, help="process text directly (no mic/speaker loop)")
    parser.add_argument("--no-face", action="store_true", help="disable face recognition")
    parser.add_argument("--no-tts", action="store_true", help="print answers without speaking")
    parser.add_argument("--voice", type=str, help="voice name from config.yaml / list_voices.py")
    parser.add_argument(
        "--wake-every-time",
        action="store_true",
        help="require the wake word for every turn (disables continuous mode)",
    )
    args = parser.parse_args()

    cfg = load_config()
    if args.wake_every_time:
        cfg.data.setdefault("conversation", {})["mode"] = "wake"

    components = build_components(cfg, voice=args.voice)
    logger = components["logger"]

    monitor = BargeInMonitor(cfg, on_speech=components["tts"].stop)
    speak = make_speaker(cfg, components["tts"], monitor, enabled=not args.no_tts)
    if args.no_face:
        components["face"].enabled = False

    if args.text:
        handle_utterance(args.text, components, speak, use_face=not args.no_face)
        return 0

    wake = WakeWordListener(cfg)
    recorder = components["recorder"]
    stt = components["stt"]
    name = str(cfg.get("assistant.name", "Li Ei"))
    continuous = str(cfg.get("conversation.mode", "continuous")).lower() == "continuous"
    idle_timeout = float(cfg.get("conversation.idle_timeout_seconds", 25))
    logger.info(
        "%s is listening (mode=%s, voice=%s)",
        name, cfg.get("conversation.mode", "continuous"), components["tts"].voice_name,
    )
    print(f'{name} is listening. Say "{cfg.get("assistant.wake_word", "hey li ei")}" to start.')

    while True:
        try:
            wake.listen(on_detect=lambda m: logger.info("Wake word: %s", m))
            if cfg.get("audio.wake_sound", True):
                speak("Yes?")

            # One session: keep the mic open after the wake word until goodbye.
            while True:
                audio = recorder.record_until_silence(
                    max_seconds=idle_timeout if continuous else cfg.get("audio.max_record_seconds", 8)
                )
                text = stt.transcribe(audio)
                if not text.strip():
                    if args.once:
                        return 0
                    continue  # still listening, like a friend waiting for you

                if is_exit(text, cfg):
                    speak("Goodbye.")
                    logger.info("Conversation ended by user")
                    if args.once:
                        return 0
                    break  # back to wake word for a fresh session

                handle_utterance(text, components, speak, use_face=not args.no_face)
                if args.once:
                    return 0
                if not continuous:
                    break  # wake-word-per-turn mode

        except KeyboardInterrupt:
            print("\nGoodbye.")
            return 0
        except Exception as exc:  # noqa: BLE001 - keep the loop alive
            logger.exception("Loop error: %s", exc)
            if args.once:
                return 1
