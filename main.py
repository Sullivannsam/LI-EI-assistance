"""Li Ei Home - main entry point.

Flow:  wake word -> session (listen -> transcribe -> answer -> listen ...)
       -> idle timeout / goodbye -> wake word again

What the loop guarantees (the original could not):
  * a session really ends after ``idle_timeout_seconds`` of silence
  * one failed sentence never kills the loop; errors back off 2,4,8..30 s
    instead of spinning at 100 % CPU, and are spoken at most once a minute
  * the face is looked up once per session (cached), not per sentence, and
    "Hello <name>" is said once per cooldown, not every utterance
  * Ctrl-C / SIGTERM stop cleanly within about a second
  * a heartbeat file lets Docker/systemd detect a frozen process
"""

from __future__ import annotations

import argparse
import logging
import re
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Iterator

from modules.audio import (
    AudioError, BargeInMonitor, MicStream, Recorder, WakeWordListener, WakeWordUnavailable,
)
from modules.brain import Brain, BrainError
from modules.coding import CodingTools
from modules.config import load_config
from modules.face import FaceVault
from modules.history import HistoryStore
from modules.learning import LearningStore
from modules.health import Heartbeat
from modules.home_assistant import HomeAssistant
from modules.identity import IdentityService
from modules.intents import LocalIntents
from modules.launcher import AppLauncher
from modules.logger import setup_logger
from modules.security import ActionGuard, contains_phrase
from modules.stt import STT
from modules.tts import TTS
from modules.vision import Vision
from modules.web import WebAccess

log = logging.getLogger("li_ei_home.main")


# --------------------------------------------------------------------------
# Wiring
# --------------------------------------------------------------------------


def build_components(cfg: Any, voice: str | None = None) -> dict[str, Any]:
    """Create every part. Nothing here opens the microphone or camera."""
    logger = setup_logger(cfg)
    for warning in cfg.validate():
        logger.warning("Config: %s", warning)
    mic = MicStream(cfg)
    recorder = Recorder(cfg, mic)
    stt = STT(cfg)
    tts = TTS(cfg, voice)
    ha = HomeAssistant(cfg)
    vision = Vision(cfg)
    face = FaceVault(cfg)
    identity = IdentityService(face, cfg)
    guard = ActionGuard(
        cfg, recorder, stt, tts, identity_refresher=lambda: identity.current(force=True)
    )
    web = WebAccess(cfg)
    history = HistoryStore(cfg)
    learning = LearningStore(cfg)
    coding = CodingTools(cfg, guard)
    launcher = AppLauncher(cfg, guard)
    brain = Brain(
        cfg, ha, vision, guard, web=web, history=history, learning=learning,
        coding=coding, launcher=launcher,
    )
    return {
        "logger": logger, "mic": mic, "recorder": recorder, "stt": stt, "tts": tts,
        "ha": ha, "vision": vision, "face": face, "identity": identity,
        "guard": guard, "brain": brain, "intents": LocalIntents(brain, cfg),
        "wake": WakeWordListener(cfg, mic),
        "web": web, "history": history, "learning": learning, "coding": coding,
        "backups": coding.backups, "reading": brain.reading, "launcher": launcher,
    }


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------


def is_exit(text: str, cfg: Any) -> bool:
    """Goodbye phrases, whole words only and only in SHORT utterances, so
    "turn off the lights, that's all I need" is not mistaken for 'stop'."""
    if len(text.split()) > 6:
        return False
    return contains_phrase(text, list(cfg.get("conversation.exit_phrases", ["goodbye", "bye"])))


def strip_wake_words(text: str, cfg: Any) -> str:
    """Remove a leading wake phrase ("Hey Li Ei, turn on...") that the recorder
    picked up from the tail of the wake word itself."""
    aliases = list(cfg.get("assistant.wake_aliases", [])) + [str(cfg.get("assistant.wake_word", ""))]
    aliases += [str(m).replace("_", " ") for m in cfg.get("audio.wake_models", [])]
    cleaned = text.strip()
    for alias in sorted({a.lower().strip() for a in aliases if a}, key=len, reverse=True):
        pattern = r"^\W*" + r"\W+".join(map(re.escape, alias.split())) + r"\b[\s,.!?:;-]*"
        cleaned, count = re.subn(pattern, "", cleaned, count=1, flags=re.IGNORECASE)
        if count:
            break
    return cleaned.strip()


# --------------------------------------------------------------------------
# The assistant
# --------------------------------------------------------------------------


class Assistant:
    def __init__(
        self,
        cfg: Any,
        comps: dict[str, Any],
        *,
        speak_enabled: bool = True,
        use_face: bool = True,
        once: bool = False,
        push_to_talk: bool = False,
    ) -> None:
        self.cfg = cfg
        self.c = comps
        self.name = str(cfg.get("assistant.name", "Li Ei"))
        self.mic: MicStream = comps["mic"]
        self.recorder: Recorder = comps["recorder"]
        self.stt: STT = comps["stt"]
        self.tts: TTS = comps["tts"]
        self.brain: Brain = comps["brain"]
        self.guard: ActionGuard = comps["guard"]
        self.intents: LocalIntents = comps["intents"]
        self.identity: IdentityService = comps["identity"]
        self.wake: WakeWordListener = comps["wake"]
        self.speak_enabled = speak_enabled
        self.use_face = use_face
        self.once = once
        self.push_to_talk = push_to_talk
        self.continuous = str(cfg.get("conversation.mode", "continuous")).lower() == "continuous"
        self.idle_timeout = float(cfg.get("conversation.idle_timeout_seconds", 25))
        self.max_record = float(cfg.get("audio.max_record_seconds", 12))
        self.greet_cooldown = float(cfg.get("face.greet_cooldown_minutes", 30)) * 60
        self.errors = 0
        self._greeted: dict[str, float] = {}
        self._last_error_spoken = float("-inf")
        self._stop = threading.Event()
        self._interrupted = False
        self.monitor: BargeInMonitor | None = None
        if bool(cfg.get("conversation.barge_in", False)) and speak_enabled:
            self.monitor = BargeInMonitor(cfg, on_speech=self.tts.stop, mic=self.mic)
        self.hb = Heartbeat(cfg, status_fn=self._status)

    # ---------- control ----------

    def stop(self) -> None:
        self._stop.set()
        self.tts.stop()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    def _status(self) -> dict[str, Any]:
        return {
            "mic_ok": self.mic.healthy,
            "mic_restarts": self.mic.restarts,
            "home_assistant_ok": self.c["ha"].available,
            "brain_circuit_open": self.brain.breaker.is_open,
            "consecutive_errors": self.errors,
        }

    # ---------- speaking ----------

    @contextmanager
    def _speaking(self) -> Iterator[None]:
        self.hb.progress("speaking")
        if self.monitor:
            self.monitor.start()
        try:
            yield
        finally:
            if self.monitor:
                self.monitor.stop()
                self._interrupted = self._interrupted or self.monitor.fired

    def say(self, text: str) -> None:
        print(f"{self.name}: {text}")
        if not self.speak_enabled:
            return
        with self._speaking():
            self.tts.speak(text)

    # ---------- one utterance ----------

    def handle(self, text: str) -> str:
        """Answer one sentence: local fast path first, then the language model."""
        person = self.identity.current() if self.use_face else "Guest"
        permissions = self.guard.permissions_for(person)

        reply = self.intents.try_handle(text, person, permissions)
        if reply:
            self.say(reply)
            return reply

        self.hb.progress("thinking")
        stream = self.tts.start_stream() if self.speak_enabled else None
        if stream is not None and self.monitor:
            self.monitor.start()
        try:
            try:
                answer = self.brain.chat(
                    text, person, permissions,
                    max_words=int(self.cfg.get("conversation.max_reply_words", 60)),
                    on_text=stream.feed if stream else None,
                )
            except BrainError as exc:
                log.warning("Brain error: %s", exc)
                answer = exc.spoken
                if stream:
                    stream.feed(answer)
            except Exception:  # noqa: BLE001 - never let one reply end the session
                log.exception("Unexpected error while answering")
                answer = "Sorry, something went wrong while I was thinking about that."
                if stream:
                    stream.feed(answer)
        finally:
            if stream is not None:
                self.hb.progress("speaking")
                stream.finish()
            if self.monitor:
                self.monitor.stop()
                self._interrupted = self._interrupted or self.monitor.fired
        print(f"{self.name}: {answer}")
        return answer

    # ---------- sessions ----------

    def _maybe_greet(self, person: str) -> bool:
        if person == "Guest" or not bool(self.cfg.get("face.greet_on_recognize", True)):
            return False
        now = time.monotonic()
        if now - self._greeted.get(person, float("-inf")) < self.greet_cooldown:
            return False
        self._greeted[person] = now
        self.say(f"Hello {person}.")
        return True

    def _wake_feedback(self) -> bool:
        """Tell the user we are listening. True if audio was played that the mic heard."""
        style = self.cfg.get("audio.wake_sound", "beep")
        if not self.speak_enabled or style in (False, "off", "none"):
            return False
        if style == "voice":
            self.say("Yes?")
            return True
        self.tts.beep()  # non-blocking: the user can start talking right away
        return False

    def run_session(self) -> None:
        """One conversation: starts at the wake word, ends on goodbye or silence."""
        self.hb.progress("listening")
        needs_flush = self._wake_feedback()
        if self.use_face:
            self.identity.reset()
            person = self.identity.current(force=True)
            needs_flush = self._maybe_greet(person) or needs_flush
        empties = 0
        while not self.stopping:
            self.hb.progress("listening")
            if self._interrupted:  # user talked over us: keep their first words
                self.mic.main.flush(keep_last=12)
                self._interrupted = False
                needs_flush = False
            audio = self.recorder.record_until_silence(
                max_seconds=self.max_record,
                wait_for_speech=self.idle_timeout,
                flush=needs_flush,
                abort=lambda: self.stopping,
            )
            needs_flush = False
            if len(audio) == 0:
                log.info("No speech for %.0fs; going back to the wake word", self.idle_timeout)
                return
            self.hb.progress("thinking")
            text = strip_wake_words(self.stt.transcribe(audio), self.cfg)
            if not text:
                empties += 1
                if empties >= 3:
                    return
                continue
            empties = 0
            print(f"You: {text}")
            if is_exit(text, self.cfg):
                self.say("Goodbye.")
                log.info("Conversation ended by user")
                return
            self.handle(text)
            self.errors = 0
            needs_flush = True  # drop the echo of our own answer
            if self.once:
                self.stop()
                return
            if not self.continuous:
                return

    # ---------- main loop ----------

    def wait_for_trigger(self) -> bool:
        """Block until the wake word (or Enter in push-to-talk mode)."""
        if self.push_to_talk:
            self.hb.suspend_stall_check = True
            try:
                input("Press Enter to talk (Ctrl-C to quit)... ")
            except EOFError:
                self.stop()
                return False
            finally:
                self.hb.suspend_stall_check = False
            return True
        while not self.stopping:
            self.hb.progress("idle")
            woke = self.wake.listen(
                timeout=1.0, on_detect=lambda m: log.info("Wake word: %s", m), flush=False
            )
            if woke:
                return True
        return False

    def _on_error(self, exc: Exception, what: str = "") -> None:
        self.errors += 1
        log.exception("Loop error%s: %s", f" ({what})" if what else "", exc)
        now = time.monotonic()
        if self.speak_enabled and now - self._last_error_spoken > 60 and not isinstance(exc, AudioError):
            self._last_error_spoken = now
            try:
                self.say("Sorry, I hit a problem. I'll keep trying.")
            except Exception:  # noqa: BLE001
                pass
        delay = min(30.0, 2.0 ** min(self.errors, 5))
        log.info("Backing off %.0fs after %d consecutive error(s)", delay, self.errors)
        self.hb.progress("error")
        self._stop.wait(delay)

    def _preload(self) -> None:
        """Load models in parallel so the first command is not slow."""
        jobs = [("speech recognition", self.stt.preload), ("voice", self.tts.preload)]
        face = self.c["face"]
        if self.use_face and face.available:
            jobs.append(("face recognition", face.preload))
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            for label, fn in jobs:
                pool.submit(self._safe, label, fn)
        log.info("Models ready in %.1fs", time.monotonic() - started)

    @staticmethod
    def _safe(label: str, fn: Any) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not preload %s: %s", label, exc)

    def startup(self) -> None:
        self.hb.progress("starting")
        self.hb.start()
        if not self.cfg.get("audio.wake_models"):
            log.info("No wake-word model configured - using push-to-talk (press Enter).")
            self.push_to_talk = True
        if not self.push_to_talk:
            try:
                self.wake.preload()
            except WakeWordUnavailable as exc:
                log.error("%s", exc)
                log.warning("Wake word unavailable - switching to push-to-talk (press Enter).")
                self.push_to_talk = True
        self.mic.start()
        self._preload()

    def run(self) -> int:
        try:
            self.startup()
        except (WakeWordUnavailable, AudioError) as exc:
            log.error("Cannot start: %s", exc)
            print(f"\nCannot start: {exc}\nRun `python main.py --doctor` to diagnose.", file=sys.stderr)
            self.hb.stop()
            return 2
        trigger = "press Enter" if self.push_to_talk else f'say "{self.cfg.get("assistant.wake_word", "hey li ei")}"'
        wake_models = ", ".join(self.cfg.get("audio.wake_models", [])) or "none (push-to-talk)"
        print(f"{self.name} is ready ({trigger}). Wake-word model(s): {wake_models}. Voice: {self.tts.voice_name}.")
        web = self.c.get("web")
        history = self.c.get("history")
        learning = self.c.get("learning")
        if web and history and learning:
            print(
                f"{self.name}: {web.status()} | remembered {history.count()} past turns | "
                f"{len(learning.list_skills())} learned skill(s)."
            )
        try:
            while not self.stopping:
                try:
                    if not self.wait_for_trigger():
                        break
                    self.run_session()
                    self.errors = 0
                except KeyboardInterrupt:
                    break
                except AudioError as exc:
                    self._on_error(exc, "microphone")
                except Exception as exc:  # noqa: BLE001 - the loop must survive anything
                    self._on_error(exc)
                if self.once and self.stopping:
                    break
        finally:
            self.shutdown()
        return 0

    def shutdown(self) -> None:
        log.info("Shutting down")
        self.tts.stop()
        self.mic.stop()
        self.hb.stop()


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _install_signals(assistant: Assistant) -> None:
    def handler(signum: int, frame: Any) -> None:  # noqa: ARG001
        if assistant.stopping:
            raise KeyboardInterrupt  # second Ctrl-C: stop waiting
        print("\nStopping...")
        assistant.stop()

    for name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, handler)
            except ValueError:  # not in the main thread
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Li Ei Home assistant")
    parser.add_argument("--once", action="store_true", help="exit after one exchange")
    parser.add_argument("--text", type=str, help="process text directly (no mic/speaker loop)")
    parser.add_argument("--chat", action="store_true", help="interactive text chat (no mic/speaker needed)")
    parser.add_argument("--no-face", action="store_true", help="disable face recognition")
    parser.add_argument("--no-tts", action="store_true", help="print answers without speaking")
    parser.add_argument("--voice", type=str, help="voice name from config.yaml / list_voices.py")
    parser.add_argument("--push-to-talk", action="store_true", help="press Enter instead of using the wake word")
    parser.add_argument("--doctor", action="store_true", help="check the setup and exit")
    parser.add_argument(
        "--wake-every-time", action="store_true",
        help="require the wake word for every turn (disables continuous mode)",
    )
    parser.add_argument("--offline", action="store_true", help="force local-only mode (no web calls)")
    parser.add_argument("--online", action="store_true", help="allow web search and research")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.wake_every_time:
        cfg.data.setdefault("conversation", {})["mode"] = "wake"
    if args.offline:
        cfg.data.setdefault("capabilities", {})["online"] = "offline"
    elif args.online:
        cfg.data.setdefault("capabilities", {})["online"] = "online"

    if args.doctor:
        from modules.doctor import run_doctor

        return run_doctor(cfg)

    comps = build_components(cfg, voice=args.voice)
    if args.no_face:
        comps["face"].enabled = False
    speak_enabled = not args.no_tts and not args.chat
    assistant = Assistant(
        cfg, comps,
        speak_enabled=speak_enabled,
        use_face=not args.no_face,
        once=args.once,
        push_to_talk=args.push_to_talk,
    )

    if args.text:
        try:  # microphone is only needed if a spoken confirmation is requested
            comps["mic"].start()
        except AudioError as exc:
            comps["logger"].info("No microphone for confirmations: %s", exc)
        try:
            assistant.handle(args.text)
        finally:
            comps["mic"].stop()
        return 0

    if args.chat:
        # Text-only REPL: works on Windows/Linux/Docker without microphone or speakers.
        print(f"{assistant.name} text chat. Type 'goodbye' to exit.")
        try:
            while not assistant.stopping:
                try:
                    line = input("You: ").strip()
                except EOFError:
                    break
                if not line:
                    continue
                if is_exit(line, cfg):
                    print(f"{assistant.name}: Goodbye.")
                    break
                assistant.handle(line)
        except KeyboardInterrupt:
            pass
        return 0

    _install_signals(assistant)
    return assistant.run()


if __name__ == "__main__":
    sys.exit(main())
