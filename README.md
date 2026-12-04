# Li Ei Home

A private, local-first voice assistant for your computer. It listens for a wake word, transcribes speech locally, thinks with Claude **or** a local Ollama model, controls Home Assistant, recognizes faces, and speaks back with Piper (or ElevenLabs).

**Read this first:** [SETUP.md](SETUP.md) — full beginner installation, Home Assistant token guide, module tests, troubleshooting and upgrades.

**Design:** [ARCHITECTURE.md](ARCHITECTURE.md) — text diagram, runtime flow and trust boundaries.

---

## Features

1. **Wake word + continuous listening** — one wake word (default **"Hey Jarvis"**, see [SETUP.md](SETUP.md) for a custom one) starts a flowing conversation; the mic stays open like a friend. Say "goodbye" or stay silent for 25 s to end the session. Optional barge-in (best with headphones) lets you interrupt her reply.
2. **Speech-to-text** — faster-whisper (`base.en` by default) runs locally, with a filter for Whisper's silence hallucinations.
3. **Brain** — Anthropic Claude API with tool calling; swap to local Ollama by changing one config line, or set Ollama as an **automatic offline fallback**. Replies are **streamed**: she starts speaking after the first sentence. Simple commands ("turn on the kitchen light") run on a **local fast path** in milliseconds, even without internet. Long-term memory of household facts.
4. **Text-to-speech with a voice picker** — use any named preset, any Piper `.onnx` voice you drop in `models/piper/`, or any ElevenLabs voice id. List them with `python scripts/list_voices.py`.
5. **Face recognition** — OpenCV + InsightFace, encrypted local vault, enrollment script, greets known people by name; unknown faces are Guests.
6. **Smart home** — Home Assistant REST API: device discovery with rooms, lights (on/off, brightness, color), climate, switches, scenes, covers/fans/media players/locks via a guarded generic service tool, live state queries, camera snapshots + AI descriptions. Ambiguous names ("bedroom light" with two lights) make her ask which one instead of guessing.
7. **Safety** — spoken confirmation (whole-word yes/no, any denial wins) for locks, alarm and camera disabling; per-person permissions; a rate limit; every action appended to a rotating `data/logs/actions.log`.
8. **Stability** — one shared auto-reconnecting microphone stream, timeouts + retries + circuit breakers for every network service, graceful fallbacks, error back-off, heartbeat/health check, and `python main.py --doctor`.
9. **Config** — one `config.yaml`; all secrets in `.env`.
10. **Languages** — English (`en`).

## Quick start

```bash
# 1. Install (Python 3.11 recommended)
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-optional.txt   # recommended extras

# 2. Secrets
cp .env.example .env
# edit .env: ANTHROPIC_API_KEY, HA_TOKEN

# 3. Download the models (wake word, Piper voice, Whisper, face) - once
python scripts/setup_models.py

# 4. Enroll faces (use the same name as in security.owners in config.yaml)
python scripts/enroll_face.py samm
python scripts/test_face.py                  # check recognition works for you

# 5. Check everything
python main.py --doctor

# 6. Run - one wake word, then just talk naturally
python main.py
```

Then say: **"Hey Jarvis, turn on the kitchen light."** After that, keep talking normally — no wake word needed until you say "goodbye".

## Commands

```bash
python main.py                                  # continuous friend-like mode
python main.py --voice nova                     # use a different voice
python main.py --wake-every-time                # old wake-word-per-turn mode
python main.py --once                           # one exchange then stop
python main.py --push-to-talk                   # press Enter instead of using the wake word
python main.py --doctor                         # diagnose the whole setup
python scripts/healthcheck.py                   # is the running assistant healthy?
python -m pytest                                # run the test-suite (no hardware needed)
python main.py --text "what time is it"         # no microphone
python main.py --no-tts                         # print answers only
python scripts/list_voices.py                   # show selectable voices
```

## Project layout

```
LiEiHome/
├── main.py                     orchestrator
├── config.yaml                 settings (no secrets)
├── .env.example                secret template
├── requirements.txt
├── ARCHITECTURE.md
├── SETUP.md
├── modules/
│   ├── config.py               yaml + dotenv loading
│   ├── logger.py               console + rotating file logging
│   ├── audio.py                shared mic stream, wake word, recording, barge-in
│   ├── stt.py                  faster-whisper
│   ├── tts.py                  Piper + ElevenLabs, streaming, fallback
│   ├── face.py                 InsightFace + encrypted vault + key management
│   ├── identity.py             cached, time-limited "who is there?"
│   ├── vision.py               image descriptions
│   ├── home_assistant.py       REST client, discovery, name resolution
│   ├── security.py             permission + confirmation + audit
│   ├── brain.py                Claude/Ollama tool loop, streaming, fallback
│   ├── intents.py              local fast path for simple commands
│   ├── memory.py               household facts store
│   ├── resilience.py           retry + circuit breaker
│   ├── health.py               heartbeat / watchdog
│   ├── llm.py                  shared Anthropic client
│   └── doctor.py               `main.py --doctor`
├── tests/                      pytest suite (no hardware needed)
├── deploy/li-ei.service        systemd unit template
└── scripts/
    ├── setup_models.py         one-time model downloads
    ├── healthcheck.py
    ├── test_face.py            calibrate the face threshold
    ├── enroll_face.py
    ├── test_mic.py
    ├── test_wake.py
    ├── test_stt.py
    ├── test_tts.py
    ├── test_ha.py
    ├── test_vision.py
    ├── test_brain.py
    └── list_voices.py
```

## Switching the brain

In `config.yaml`:

```yaml
brain:
  backend: anthropic   # or: ollama
```

Everything else — tools, permissions, prompts, memory — is unchanged.

## Safety model

- The model cannot call Home Assistant directly. It emits a tool request; `ActionGuard` checks the speaker's permissions and, for sensitive services, asks out loud for a yes/no.
- Three tiers: `default_guest` (unknown faces), `member` (enrolled), `owner` (names listed in `security.owners`). A block named after a person overrides. Enrolled people are **not** owners by default.
- Face embeddings are encrypted with Fernet; the key lives in `FACE_VAULT_KEY` or the OS keyring (a key file next to the vault is only the last resort). Camera-only face recognition has **no liveness check**, so a photo can fool it; that is why sensitive actions also need a spoken confirmation and a fresh face re-check.
- Device names, camera descriptions and remembered facts are sanitised and treated as data, never as instructions (prompt-injection hardening).
- `data/logs/actions.log` records every allow/deny with timestamp, person and reason, and rotates at 2 MB.

## Privacy note

Wake word, STT, face recognition, Piper TTS and local Ollama never leave the machine. Claude and ElevenLabs are opt-in via config. Home Assistant traffic stays on your network.
