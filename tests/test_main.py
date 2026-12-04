import types

import numpy as np
import pytest

import main as main_mod
from main import Assistant, is_exit, strip_wake_words
from modules.audio import AudioError, WakeWordUnavailable
from modules.brain import BrainError


SPEECH = np.ones(8000, dtype=np.float32) * 0.1
NOTHING = np.zeros(0, dtype=np.float32)


class FakeSub:
    def __init__(self): self.flushes = []
    def flush(self, keep_last=0): self.flushes.append(keep_last)


class FakeMic:
    healthy, restarts = True, 0
    def __init__(self): self.main = FakeSub(); self.started = self.stopped = False
    def start(self): self.started = True
    def stop(self): self.stopped = True


class FakeRecorder:
    def __init__(self, audios): self.audios, self.calls = list(audios), []
    def record_until_silence(self, **kw):
        self.calls.append(kw)
        return self.audios.pop(0) if self.audios else NOTHING


class FakeSTT:
    def __init__(self, texts): self.texts = list(texts)
    def transcribe(self, audio): return self.texts.pop(0) if self.texts else ""
    def preload(self): pass


class FakeStream:
    def __init__(self, tts): self.tts, self.text = tts, ""
    def feed(self, d): self.text += d
    def finish(self): self.tts.said.append(self.text)


class FakeTTS:
    voice_name = "fake"
    def __init__(self): self.said, self.beeps, self.stops = [], 0, 0
    def speak(self, t, **kw): self.said.append(t); return True
    def start_stream(self): return FakeStream(self)
    def beep(self): self.beeps += 1
    def stop(self): self.stops += 1
    def preload(self): pass


class FakeBrain:
    def __init__(self, replies=None): self.replies, self.calls = list(replies or []), []
    breaker = types.SimpleNamespace(is_open=False)
    def chat(self, text, person, permissions=None, max_words=None, on_text=None):
        self.calls.append((text, person))
        r = self.replies.pop(0) if self.replies else "ok"
        if isinstance(r, Exception):
            raise r
        if on_text: on_text(r)
        return r


class FakeIntents:
    def __init__(self, table=None): self.table = table or {}
    def try_handle(self, text, person, perms=None): return self.table.get(text)


class FakeIdentity:
    def __init__(self, who="samm"): self.who, self.resets = who, 0
    def reset(self): self.resets += 1
    def current(self, force=False): return self.who


class FakeGuard:
    def permissions_for(self, p): return {"allow_domains": ["light"]}


class FakeWake:
    def __init__(self, hits=None): self.hits, self.loaded = list(hits or []), False
    def preload(self): self.loaded = True
    def listen(self, timeout=None, on_detect=None, flush=True):
        return self.hits.pop(0) if self.hits else None


def make(make_cfg, audios=(), texts=(), replies=None, intents=None, who="samm", cfg_over=None, **kw):
    cfg = make_cfg(cfg_over)
    comps = {
        "mic": FakeMic(), "recorder": FakeRecorder(audios), "stt": FakeSTT(texts), "tts": FakeTTS(),
        "brain": FakeBrain(replies), "guard": FakeGuard(), "intents": FakeIntents(intents),
        "identity": FakeIdentity(who), "wake": FakeWake(["hey_jarvis"]), "face": types.SimpleNamespace(available=False),
        "ha": types.SimpleNamespace(available=True),
    }
    a = Assistant(cfg, comps, **kw)
    return a, comps


def test_is_exit_and_wake_strip(make_cfg):
    cfg = make_cfg()
    assert is_exit("goodbye", cfg) and is_exit("ok bye", cfg)
    assert not is_exit("turn off the light that's all I need right now thanks", cfg)   # long sentence
    assert not is_exit("maybe tomorrow", cfg)                                           # whole words only
    cfg2 = make_cfg({"assistant.wake_aliases": ["hey li ei"], "audio.wake_models": ["hey_jarvis"]})
    assert strip_wake_words("Hey Jarvis, turn on the light", cfg2) == "turn on the light"
    assert strip_wake_words("hey li ei what time is it", cfg2) == "what time is it"
    assert strip_wake_words("Hey Jarvis", cfg2) == ""
    assert strip_wake_words("turn on the light", cfg2) == "turn on the light"


def test_session_ends_on_idle_timeout(make_cfg):
    a, c = make(make_cfg, audios=[NOTHING])
    a.run_session()                           # the original looped here forever
    assert c["brain"].calls == [] and c["recorder"].calls[0]["wait_for_speech"] == a.idle_timeout


def test_conversation_flow_flush_and_exit(make_cfg):
    a, c = make(make_cfg, audios=[SPEECH, SPEECH, SPEECH],
                texts=["Hey Jarvis turn on the thing", "what is two plus two", "goodbye"],
                replies=["Done.", "Four."], use_face=False,
                cfg_over={"audio.wake_models": ["hey_jarvis"]})
    a.run_session()
    assert [x[0] for x in c["brain"].calls] == ["turn on the thing", "what is two plus two"]
    flushes = [call["flush"] for call in c["recorder"].calls]
    assert flushes == [False, True, True]     # keep words said right after the wake word; drop our own echo afterwards
    assert c["tts"].said[-1] == "Goodbye." and c["tts"].beeps == 1


def test_greeting_forces_flush_of_its_own_echo(make_cfg):
    a, c = make(make_cfg, audios=[SPEECH, SPEECH], texts=["hello", "bye"], use_face=True)
    a.run_session()
    assert c["recorder"].calls[0]["flush"] is True      # we spoke "Hello samm." so drop the echo


def test_local_intent_bypasses_llm(make_cfg):
    a, c = make(make_cfg, audios=[SPEECH, SPEECH], texts=["turn on the light", "bye"],
                intents={"turn on the light": "Okay, light turned on."})
    a.run_session()
    assert c["brain"].calls == [] and "Okay, light turned on." in c["tts"].said


def test_brain_error_is_spoken_and_session_survives(make_cfg):
    a, c = make(make_cfg, audios=[SPEECH, SPEECH, SPEECH], texts=["hello", "again", "bye"],
                replies=[BrainError("x", "I can't reach my brain right now."), "Hi again."])
    a.run_session()
    assert "I can't reach my brain right now." in c["tts"].said and "Hi again." in c["tts"].said


def test_unexpected_exception_does_not_end_session(make_cfg):
    a, c = make(make_cfg, audios=[SPEECH, SPEECH, SPEECH], texts=["hello", "again", "bye"],
                replies=[RuntimeError("boom"), "fine"])
    a.run_session()
    assert any("went wrong" in s for s in c["tts"].said) and "fine" in c["tts"].said


def test_greeting_once_per_cooldown_not_per_sentence(make_cfg):
    a, c = make(make_cfg, audios=[SPEECH, SPEECH, SPEECH], texts=["one", "two", "bye"], use_face=True)
    a.run_session()
    assert c["tts"].said.count("Hello samm.") == 1
    c["recorder"].audios = [NOTHING]
    a.run_session()                                         # second session within cooldown
    assert c["tts"].said.count("Hello samm.") == 1


def test_empty_transcripts_eventually_return_to_wake(make_cfg):
    a, c = make(make_cfg, audios=[SPEECH] * 5, texts=["", "", "", "never reached"])
    a.run_session()
    assert c["brain"].calls == []


def test_once_stops_after_one_exchange(make_cfg):
    a, c = make(make_cfg, audios=[SPEECH, SPEECH], texts=["hello", "bye"], once=True)
    a.run_session()
    assert a.stopping and len(c["brain"].calls) == 1


def test_error_backoff_grows_and_resets(make_cfg, monkeypatch):
    a, c = make(make_cfg)
    delays = []
    monkeypatch.setattr(a._stop, "wait", lambda d=None: delays.append(d) or False)
    for _ in range(4):
        a._on_error(RuntimeError("x"))
    assert delays == [2.0, 4.0, 8.0, 16.0]
    for _ in range(5):
        a._on_error(RuntimeError("x"))
    assert max(delays) == 30.0
    spoken = [s for s in c["tts"].said if "hit a problem" in s]
    assert len(spoken) == 1                                  # not chatty: once a minute at most


def test_run_loop_survives_errors_and_stops_cleanly(make_cfg, monkeypatch):
    a, c = make(make_cfg, audios=[SPEECH], texts=["hello"], once=True, cfg_over={"health.file": "h.json"})
    monkeypatch.setattr(a._stop, "wait", lambda d=None: False)
    attempts = {"n": 0}
    real = a.run_session
    def flaky():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise AudioError("mic hiccup")
        real()
    a.run_session = flaky
    c["wake"].hits = ["hey_jarvis", "hey_jarvis"]
    assert a.run() == 0
    assert attempts["n"] == 2 and c["mic"].started and c["mic"].stopped


def test_wake_failure_without_tty_exits_cleanly(make_cfg, monkeypatch, capsys):
    a, c = make(make_cfg, cfg_over={"health.file": "h.json"})
    def bad(): raise WakeWordUnavailable("models missing")
    c["wake"].preload = bad
    monkeypatch.setattr(main_mod.sys, "stdin", types.SimpleNamespace(isatty=lambda: False))
    assert a.run() == 2
    assert "doctor" in capsys.readouterr().err


def test_wake_failure_with_tty_falls_back_to_push_to_talk(make_cfg, monkeypatch):
    a, c = make(make_cfg, cfg_over={"health.file": "h.json"})
    def bad(): raise WakeWordUnavailable("models missing")
    c["wake"].preload = bad
    monkeypatch.setattr(main_mod.sys, "stdin", types.SimpleNamespace(isatty=lambda: True))
    a.startup()
    assert a.push_to_talk is True
    a.hb.stop()


def test_barge_in_keeps_user_words(make_cfg):
    a, c = make(make_cfg, audios=[SPEECH, NOTHING], texts=["hello"])
    a._interrupted = True
    a.run_session()
    assert c["mic"].main.flushes == [12] and c["recorder"].calls[0]["flush"] is False
