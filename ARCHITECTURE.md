# Li Ei Home — Architecture

## Text diagram

```
                          ┌──────────────────────────────┐
                          │  Microphone (always on)      │
                          │  sounddevice @ 16 kHz        │
                          └───────────────┬──────────────┘
                                          │ 80 ms chunks
                                          ▼
                          ┌──────────────────────────────┐
                          │  Wake word (openWakeWord)    │
                          │  "Hey Li Ei" / alias model   │
                          └───────────────┬──────────────┘
                                          │ detected
                                          ▼
                          ┌──────────────────────────────┐
                          │  Recorder (until silence)    │
                          └───────────────┬──────────────┘
                                          │ PCM float32
                                          ▼
┌─────────────────┐         ┌──────────────────────────────┐
│ Webcam / OpenCV │──frame─▶│  Face recognition (InsightFace)│
│  (on wake)      │         │  encrypted local face vault  │
└─────────────────┘         │  → owner | family | Guest    │
                            └───────────────┬──────────────┘
                                            │ identity + permissions
                                            ▼
                            ┌──────────────────────────────┐
                            │  STT (faster-whisper, local) │
                            │  "turn on the kitchen light"│
                            └───────────────┬──────────────┘
                                            │ text
                                            ▼
  ┌────────────────────────────────────────────────────────────────┐
  │ BRAIN  (Anthropic Claude API  ⇄  swap to local Ollama)         │
  │  • system prompt = identity + person + permissions + devices   │
  │  • short conversation memory (deque, N turns)                  │
  │  • tool/function calling loop                                  │
  └───────┬──────────────────────────────────────────┬─────────────┘
          │ tool_use                                  │ final answer
          ▼                                          │
  ┌────────────────────────────────────────┐          │
  │ ACTION GUARD + AUDIT LOG               │          │
  │  • guest permission check              │          │
  │  • spoken "yes/no" confirmation for    │          │
  │    locks, alarm, camera disable        │          │
  │  • append JSON line to actions.log     │          │
  └───────┬────────────────────────────────┘          │
          │ allowed tool call                         │
          ▼                                          │
  ┌────────────────────────────────────────┐          │
  │ Home Assistant REST API                │          │
  │  GET /api/states   → device list       │          │
  │  POST /api/services/<domain>/<service> │          │
  │  GET /api/camera_proxy/... → snapshot  │          │
  └───────┬────────────────────────────────┘          │
          │                                           │
          │ camera bytes                              │
          ▼                                           │
  ┌────────────────────────────────────────┐          │
  │ VISION (Claude or Ollama, image in)    │          │
  │  "A person is at the front door..."    │          │
  └───────┬────────────────────────────────┘          │
          └───────────────────tool result──────────────┘
                                          │
                                          ▼
                          ┌──────────────────────────────┐
                          │ TTS (Piper local / ElevenLabs)│
                          │  → speakers                  │
                          └──────────────────────────────┘

  Local-only data:  data/faces/*  (Fernet encrypted),  data/logs/actions.log
  Secrets:          .env  (never committed)
  Config:           config.yaml
```

## Runtime flow (friend-like conversation)

1. `main.py` starts the always-on wake-word listener. One "Hey Li Ei" opens a session.
2. In `continuous` mode the mic **stays open** — no wake word for follow-ups.
3. Each utterance is recorded until silence; a webcam frame identifies the speaker.
4. faster-whisper (tiny.en by default) transcribes locally for fast turn-taking.
5. `Brain` builds a prompt with the person's permissions, a short reply-word limit, and a freshly fetched Home Assistant device list.
6. Claude (or Ollama) returns text or a tool call.
7. `ActionGuard` checks permissions, asks for spoken confirmation when needed, and logs the decision.
8. `HomeAssistant` performs the action; `Vision` can describe camera snapshots.
9. The tool result goes back into the brain; the final answer is spoken by the **selected voice** (any Piper `.onnx` or ElevenLabs id).
10. `BargeInMonitor` watches the mic during playback — talking over Li Ei stops her reply immediately.
11. "Goodbye" (or the idle timeout) ends the session and returns to wake-word mode.

Use `conversation.mode: wake` or `--wake-every-time` for the old trigger-per-turn behavior.

## Trust boundaries

- **Never auto-approved:** lock/unlock, alarm arm/disarm, camera disable (configurable).
- **Guests** inherit `permissions.default_guest` from `config.yaml` and cannot use denied services even if the model asks.
- Face embeddings are encrypted at rest with a locally generated Fernet key. No cloud face service.
- Audio, STT, wake word, face embeddings and Piper TTS stay on the machine. Only the chosen brain backend (and optional ElevenLabs) leave it.

## Folder structure

```
LiEiHome/
├── ARCHITECTURE.md          ← this file
├── README.md                ← features, testing, troubleshooting, upgrades
├── SETUP.md                 ← beginner setup + Home Assistant guide
├── requirements.txt
├── config.yaml              ← all settings (no secrets)
├── .env.example             ← copy to .env and fill in keys
├── .gitignore
├── main.py                  ← orchestrator / entry point
├── modules/
│   ├── __init__.py
│   ├── config.py            ← config.yaml + .env loading
│   ├── logger.py            ← file + console logging
│   ├── audio.py             ← wake word, recording, playback helpers
│   ├── stt.py               ← faster-whisper
│   ├── tts.py               ← Piper + ElevenLabs
│   ├── face.py              ← InsightFace enrollment + encrypted vault
│   ├── vision.py            ← image description via Claude/Ollama
│   ├── home_assistant.py    ← REST client + device discovery
│   ├── security.py          ← confirmation + permission + audit log
│   └── brain.py             ← Claude/Ollama tool-calling loop + memory
├── scripts/
│   ├── enroll_face.py
│   ├── test_mic.py
│   ├── test_wake.py
│   ├── test_stt.py
│   ├── test_tts.py
│   ├── test_vision.py
│   ├── test_ha.py
│   └── test_brain.py
├── data/                    ← created at runtime, ignored by git
│   ├── faces/               ← secret.key + faces.enc
│   ├── logs/actions.log
│   └── cache/
└── models/                  ← downloaded Piper / wake models (ignored)
```
