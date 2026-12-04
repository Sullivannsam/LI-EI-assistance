import sys
import types

import pytest

import modules.tts as tts_mod
from modules.tts import SentenceBuffer, TTS, make_beep, split_sentences


def test_sentence_buffer_streaming():
    b = SentenceBuffer(min_chars=20)
    out = []
    for piece in ["Sure", ". I turned the kitchen", " light on for you.", " Anything else", " I can do?", " Bye"]:
        out += b.feed(piece)
    out += b.flush()
    assert out[0] == "Sure. I turned the kitchen light on for you."
    assert " ".join(out).replace("  ", " ").endswith("Bye")
    assert "".join(out).replace(" ", "") == "Sure.Iturnedthekitchenlightonforyou.Anythingelse" \
        "Icando?Bye".replace(" ", "")


def test_decimals_not_split():
    b = SentenceBuffer(min_chars=5)
    out = b.feed("It is 24.5 degrees in the living room. ")
    assert out == ["It is 24.5 degrees in the living room."]


def test_split_sentences_merges_tiny_pieces():
    parts = split_sentences("Hi. Ok. The living room is now cool and comfortable. Enjoy!")
    assert all(len(p) >= 10 for p in parts)


def test_beep_is_valid_wav():
    import io, wave
    with wave.open(io.BytesIO(make_beep())) as w:
        assert w.getframerate() == 22050 and w.getnframes() > 1000


class FakeVoice:
    def synthesize(self, text, syn_config=None):
        assert syn_config is not None and syn_config.length_scale == 1.0   # new piper API
        yield types.SimpleNamespace(audio_int16_bytes=b"\x01\x00" * 800, sample_rate=22050)


@pytest.fixture
def fake_piper(monkeypatch):
    mod = types.ModuleType("piper")
    from dataclasses import dataclass
    @dataclass
    class SynthesisConfig:
        speaker_id: int | None = None
        length_scale: float | None = None
    mod.SynthesisConfig = SynthesisConfig
    monkeypatch.setitem(sys.modules, "piper", mod)


def test_piper_uses_new_api(make_cfg, fake_piper):
    t = TTS(make_cfg({"tts.voice": "piper", "tts.piper.length_scale": 1.0}))
    t._piper_voice = lambda path: FakeVoice()
    audio = t._piper_audio("hello", {"model_path": "x.onnx"})
    assert audio[:4] == b"RIFF"


def test_elevenlabs_failure_falls_back_to_piper_and_backs_off(make_cfg, fake_piper, monkeypatch):
    t = TTS(make_cfg({"tts.voice": "elevenlabs:abc"}))
    t._piper_voice = lambda path: FakeVoice()
    attempts = []
    def boom(text, spec):
        attempts.append(1); raise RuntimeError("offline")
    t._elevenlabs_audio = boom
    assert t._synthesize_uncached("one")[:4] == b"RIFF"
    assert t._synthesize_uncached("two")[:4] == b"RIFF"
    assert len(attempts) == 1          # second call skipped the dead service entirely


def test_speak_never_raises_without_any_voice(make_cfg, capsys):
    t = TTS(make_cfg({"tts.voice": "piper"}))   # no model file, no piper installed
    assert t.speak("Hello there, this should not crash anything") is False
    assert "voice unavailable" in capsys.readouterr().out


def test_speak_raise_errors_flag(make_cfg):
    t = TTS(make_cfg({"tts.voice": "piper"}))
    with pytest.raises(Exception):
        t.speak("x", raise_errors=True)


def test_phrase_cache(make_cfg, fake_piper):
    t = TTS(make_cfg({"tts.voice": "piper"}))
    calls = []
    t._piper_voice = lambda path: (calls.append(1), FakeVoice())[1]
    t._synthesize("Yes?"); t._synthesize("Yes?")
    # voice object created once per synth call, but audio generated only once
    assert t._phrases[(t.voice_name, "Yes?")][:4] == b"RIFF" and len(calls) == 1
