# Li Ei Home

A private, local-first voice assistant for your computer. It listens for a wake word, transcribes speech locally, thinks with Claude **or** a local Ollama model, controls Home Assistant, recognizes faces, and speaks back with Piper (or ElevenLabs).

**Read this first:** [SETUP.md](SETUP.md) — full beginner installation, Home Assistant token guide, module tests, troubleshooting and upgrades.

**Design:** [ARCHITECTURE.md](ARCHITECTURE.md) — text diagram, runtime flow and trust boundaries.

---

## Features

1. **Wake word + continuous listening** — one "Hey Li Ei" starts a flowing conversation; the mic stays open like a friend, no click or re-trigger each turn. Say "goodbye" to end the session. Barge-in lets you interrupt her reply.
2. **Speech-to-text** — faster-whisper (`tiny.en` by default) runs locally for quick replies.
3. **Brain** — Anthropic Claude API with tool calling; swap to local Ollama by changing one config line. Short rolling conversation memory, short spoken answers.
4. **Text-to-speech with a voice picker** — use any named preset, any Piper `.onnx` voice you drop in `models/piper/`, or any ElevenLabs voice id. List them with `python scripts/list_voices.py`.
5. **Face recognition** — OpenCV + InsightFace, encrypted local vault, enrollment script, greets known people by name; unknown faces are Guests.
6. **Smart home** — Home Assistant REST API: device discovery first, then lights (on/off, brightness, color), climate (on/off, temperature, mode), switches, scenes, camera snapshots + AI descriptions.
7. **Safety** — spoken confirmation for locks, alarm and camera disabling; every action appended to `data/logs/actions.log`.
8. **Config** — one `config.yaml`; all secrets in `.env`.
9. **Languages** — English (`en`).

## Quick start

```bash
# 1. Install
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 2. Secrets
cp .env.example .env
# edit .env: ANTHROPIC_API_KEY, HA_TOKEN

# 3. Add a Piper voice to models/piper/
#    en_US-amy-medium.onnx + .onnx.json

# 4. Pick a voice and enroll faces
python scripts/list_voices.py
python scripts/enroll_face.py samm

# 5. Run — one wake word, then just talk naturally
python main.py
```

Then say: **"Hey Li Ei, turn on the kitchen light."** After that, keep talking normally — no wake word needed until you say "goodbye".

## Commands

```bash
python main.py                                  # continuous friend-like mode
python main.py --voice nova                     # use a different voice
python main.py --wake-every-time                # old wake-word-per-turn mode
python main.py --once                           # one exchange then stop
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
│   ├── logger.py               console + audit file logging
│   ├── audio.py                wake word + recording
│   ├── stt.py                  faster-whisper
│   ├── tts.py                  Piper + ElevenLabs
│   ├── face.py                 InsightFace + encrypted vault
│   ├── vision.py               image descriptions
│   ├── home_assistant.py       REST client + device discovery
│   ├── security.py             permission + confirmation + audit
│   └── brain.py                Claude/Ollama tool loop + memory
└── scripts/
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
- Guests come from `permissions.default_guest`; enrolled people can have their own section in `config.yaml`.
- Face embeddings are encrypted with Fernet; the key stays on disk at `data/faces/secret.key`.
- `data/logs/actions.log` records every allow/deny with timestamp, person and reason.

## Privacy note

Wake word, STT, face recognition, Piper TTS and local Ollama never leave the machine. Claude and ElevenLabs are opt-in via config. Home Assistant traffic stays on your network.
