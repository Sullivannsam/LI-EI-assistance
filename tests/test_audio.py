import time

import numpy as np
import pytest

from modules.audio import (
    AudioError, BargeInMonitor, MicStream, Recorder, SpeechDetector, WakeWordListener, BLOCK,
)


def tone(amp=0.2, n=BLOCK):
    t = np.arange(n) / 16000
    return (np.sin(2 * np.pi * 220 * t) * amp * 32767).astype(np.int16)


def quiet(n=BLOCK):
    return (np.random.default_rng(0).normal(0, 8, n)).astype(np.int16)


def test_detector_threshold_and_noise_floor():
    det = SpeechDetector(use_webrtc=False)
    assert det.is_speech(tone(0.2))
    assert not det.is_speech(quiet())


def test_recorder_returns_speech_and_stops_on_silence(make_cfg):
    cfg = make_cfg({"audio.silence_duration": 0.3, "audio.vad": "energy"})
    mic = MicStream(cfg)
    rec = Recorder(cfg, mic)
    for _ in range(3):
        mic.feed(quiet())
    for _ in range(6):
        mic.feed(tone())
    for _ in range(6):
        mic.feed(quiet())
    audio = rec.record_until_silence(max_seconds=5, wait_for_speech=2, flush=False)
    assert audio.dtype == np.float32
    assert 0.4 < len(audio) / 16000 < 1.6
    assert float(np.max(np.abs(audio))) > 0.1


def test_recorder_idle_returns_empty(make_cfg):
    cfg = make_cfg({"audio.vad": "energy"})
    mic = MicStream(cfg)
    rec = Recorder(cfg, mic)
    start = time.monotonic()
    audio = rec.record_until_silence(max_seconds=5, wait_for_speech=0.5)
    assert len(audio) == 0
    assert time.monotonic() - start < 2


def test_single_click_is_not_speech(make_cfg):
    cfg = make_cfg({"audio.silence_duration": 0.2, "audio.vad": "energy"})
    mic = MicStream(cfg)
    rec = Recorder(cfg, mic)
    mic.feed(tone())  # one loud block (a click)
    for _ in range(8):
        mic.feed(quiet())
    assert len(rec.record_until_silence(wait_for_speech=0.6, flush=False)) == 0


def test_recorder_raises_when_mic_dead(make_cfg):
    cfg = make_cfg({"audio.stall_seconds": 0.1, "audio.vad": "energy"})
    rec = Recorder(cfg, MicStream(cfg))
    rec.mic.stall_seconds = 0.1
    import modules.audio as audio
    orig = audio.time.monotonic
    base = orig()
    calls = {"n": 0}

    def fake():
        calls["n"] += 1
        return base + calls["n"] * 0.5  # time races forward, no audio arrives

    audio.time.monotonic = fake
    try:
        with pytest.raises(AudioError):
            rec.record_until_silence(max_seconds=100, wait_for_speech=100)
    finally:
        audio.time.monotonic = orig


def test_mic_supervisor_reopens_after_failure(make_cfg):
    cfg = make_cfg({"audio.stall_seconds": 0.3})
    opened = []

    class FakeStream:
        def __init__(self, cb): opened.append(self)
        def start(self): pass
        def stop(self): pass
        def close(self): pass

    mic = MicStream(cfg, stream_factory=lambda cb: FakeStream(cb))
    mic.start()
    assert len(opened) == 1
    time.sleep(1.6)  # no blocks arrive -> considered stalled -> reopened
    mic.stop()
    assert len(opened) >= 2 and mic.restarts >= 1


def test_subscription_drops_oldest_when_full(make_cfg):
    mic = MicStream(make_cfg())
    sub = mic.subscribe(maxsize=2)
    for i in range(4):
        mic.feed(np.full(4, i, dtype=np.int16))
    assert sub.get(0.01)[0] == 2 and sub.get(0.01)[0] == 3


class FakeModel:
    def __init__(self, scores): self.scores, self.i, self.resets = scores, 0, 0
    def predict(self, chunk):
        s = self.scores[min(self.i, len(self.scores) - 1)]; self.i += 1
        return {"hey_jarvis": [s]}
    def reset(self): self.resets += 1


def test_wake_requires_patience_and_resets(make_cfg):
    cfg = make_cfg({"audio.wake_patience": 2, "audio.wake_cooldown_seconds": 0})
    mic = MicStream(cfg)
    w = WakeWordListener(cfg, mic)
    w._model = FakeModel([0.0, 0.9, 0.0, 0.9, 0.9])
    for _ in range(5):
        mic.feed(quiet())
    hits = []
    assert w.listen(timeout=2, on_detect=hits.append, flush=False) == "hey_jarvis"
    assert w._model.i == 5  # the lone 0.9 spike did not trigger; the pair did
    assert w._model.resets == 1 and hits == ["hey_jarvis"]


def test_wake_timeout(make_cfg):
    cfg = make_cfg()
    w = WakeWordListener(cfg, MicStream(cfg))
    w._model = FakeModel([0.0])
    assert w.listen(timeout=0.3) is None


def test_barge_in_ignores_steady_echo_but_fires_on_louder_speech(make_cfg):
    cfg = make_cfg({"conversation.barge_in_grace_seconds": 0.2, "conversation.barge_in_hold_seconds": 0.16})
    mic = MicStream(cfg)
    fired = []
    mon = BargeInMonitor(cfg, on_speech=lambda: fired.append(1), mic=mic)
    mon.start()
    for _ in range(4):               # grace period: own voice echo at ~0.06
        mic.feed(tone(0.06)); time.sleep(0.06)
    for _ in range(6):               # echo continues -> must NOT fire
        mic.feed(tone(0.06)); time.sleep(0.05)
    assert not fired
    for _ in range(6):               # user talks over her, much louder
        mic.feed(tone(0.5)); time.sleep(0.05)
    time.sleep(0.2)
    mon.stop()
    assert fired


def test_flush_keep_last(make_cfg):
    mic = MicStream(make_cfg())
    for i in range(6):
        mic.feed(np.full(4, i, dtype=np.int16))
    assert mic.main.flush(keep_last=2) == 4
    assert mic.main.get(0.01)[0] == 4 and mic.main.get(0.01)[0] == 5 and mic.main.get(0.01) is None
