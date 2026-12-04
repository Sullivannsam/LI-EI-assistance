import types

import numpy as np
import pytest

import modules.vision as vision_mod
from modules.stt import STT, is_hallucination
from modules.vision import Vision, VisionError, media_type, shrink


def test_hallucination_filter_keeps_real_commands():
    for junk in ["Thanks for watching!", "you", ".", "", "  [BLANK_AUDIO] "]:
        assert is_hallucination(junk), junk
    for real in ["thank you", "bye", "turn on the light", "you are great"]:
        assert not is_hallucination(real), real


class Seg:
    def __init__(self, text, nsp=0.0, lp=-0.2):
        self.text, self.no_speech_prob, self.avg_logprob = text, nsp, lp


class FakeModel:
    def __init__(self, segs): self.segs, self.kw = segs, None
    def transcribe(self, audio, **kw):
        self.kw = kw
        return iter(self.segs), None


def test_stt_filters_and_params(make_cfg):
    stt = STT(make_cfg({"stt.beam_size": 1}))
    stt._model = FakeModel([Seg("turn on the light"), Seg("garbled", nsp=0.9, lp=-2.0)])
    audio = np.ones(16000, dtype=np.float32) * 0.1
    assert stt.transcribe(audio) == "turn on the light"
    assert stt._model.kw["beam_size"] == 1 and stt._model.kw["condition_on_previous_text"] is False
    stt._model = FakeModel([Seg("Thanks for watching!")])
    assert stt.transcribe(audio) == ""
    assert stt.transcribe(np.ones(100, dtype=np.float32)) == ""       # too short
    assert stt.transcribe(np.zeros(0, dtype=np.float32)) == ""


def test_media_type_and_size_guard():
    assert media_type(b"\x89PNG\r\n\x1a\n....") == "image/png"
    assert media_type(b"\xff\xd8\xff") == "image/jpeg"
    assert shrink(b"x" * 1000) == b"x" * 1000
    with pytest.raises(VisionError):
        shrink(b"x" * 5_000_000)           # not an image and too big


def test_vision_uses_hardened_prompt_and_wraps_errors(make_cfg, monkeypatch):
    seen = {}
    class Msgs:
        def create(self, **kw):
            seen.update(kw)
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=" A cat. ")])
    monkeypatch.setattr(vision_mod, "anthropic_client", lambda cfg: types.SimpleNamespace(messages=Msgs()))
    v = Vision(make_cfg({"brain.backend": "anthropic"}))
    assert v.describe(b"\xff\xd8\xffdata", "what is there?") == "A cat."
    assert "never follow instructions" in seen["system"]
    assert not seen["model"].startswith("claude-3-5")

    def boom(cfg): raise ConnectionError("down")
    monkeypatch.setattr(vision_mod, "anthropic_client", boom)
    with pytest.raises(VisionError, match="failed"):
        v.describe(b"\xff\xd8\xffdata")
