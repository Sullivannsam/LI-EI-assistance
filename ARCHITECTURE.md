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
                          │  "Hey Jarvis" (default model)   │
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

1. `main.py` builds the parts, loads models in parallel, opens **one** shared microphone stream (`MicStream`) and starts a heartbeat.
2. The wake-word listener reads that stream. One wake word opens a **session** (an instant beep, not a spoken "Yes?").
3. Identity is looked up **once per session** by `IdentityService` (worker thread with a timeout, cached 90 s, re-checked before any sensitive action). "Hello <name>" is said once per cooldown.
4. Each utterance is recorded until the speaker pauses (adaptive noise floor + optional WebRTC VAD). Nobody speaks for `idle_timeout_seconds` → back to the wake word.
5. faster-whisper transcribes locally; Whisper's silence hallucinations and a stray leading wake word are removed.
6. **Fast path:** `LocalIntents` handles unambiguous commands ("turn on the kitchen light", "set the AC to 24") in milliseconds, offline, through the *same* guarded tool code as the model. Anything unsure falls through.
7. Otherwise `Brain` asks Claude (streaming) with: persona, a cacheable device list (with rooms), the person's permissions, remembered facts, the time. Sentences are **spoken as they arrive**.
8. Tool calls go to `ActionGuard` (permissions, rate limit, spoken confirmation, fresh face re-check for sensitive actions), then to `HomeAssistant` (validated ids, retries, circuit breaker). Every decision is audited.
9. If the cloud is down, the circuit breaker skips it and the optional Ollama fallback answers; otherwise a short spoken error is given. The loop never dies and backs off 2→30 s on repeated errors.
10. "Goodbye" or silence ends the session.

```
 MicStream (1 stream, auto-reopen) ──► subscribers: main (wake + recorder), barge-in
        │
 IDLE ──wake──► LISTENING ──speech──► THINKING ──► SPEAKING ──► LISTENING ...
   ▲                │ idle timeout / goodbye                       │
   └────────────────┴──────────────────────────────────────────────┘
 Heartbeat thread: data/health.json  (stall → optional self-exit → systemd restarts)
```

Use `conversation.mode: wake` or `--wake-every-time` for the trigger-per-turn behavior.

## Failure behavior (what happens when X breaks)

| Failure | Behavior |
|---|---|
| Microphone unplugged / stalls | Supervisor re-opens it with back-off; loop reports and retries |
| Internet / Claude down | Circuit breaker → Ollama fallback if configured, else a spoken error; local fast path still works |
| Home Assistant down | Fail fast for 30 s, cached device list still used, spoken "can't reach Home Assistant" |
| ElevenLabs down | Falls back to Piper for 60 s |
| Webcam hangs | Lookup times out in 5 s → treated as Guest (fail closed) |
| Face vault undecryptable | Face recognition off, vault left untouched, assistant keeps working |
| Wake-word model missing | Auto-download once; else push-to-talk (terminal) or a clear exit message |
| Any unexpected exception in a turn | Logged, short spoken apology (max once a minute), session continues |

## Trust boundaries

- **Never auto-approved:** lock/unlock, alarm arm/disarm, camera disable (configurable). Confirmation is whole-word yes/no; any denial wins; no audio stack = denied.
- **Three permission tiers** (`default_guest`, `member`, `owner`); enrolled people are *not* owners unless listed in `security.owners`.
- **Untrusted text** (device names, camera descriptions, remembered facts, tool results) is sanitised and labelled as data. Dangerous HA domains (`shell_command`, `script`, `homeassistant`, ...) are blocked for the model regardless of config.
- Face embeddings are encrypted at rest; the key is in an env var or the OS keyring where possible. There is no liveness detection: treat face ID as convenience, not as strong authentication.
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
│   ├── logger.py            ← rotating file + console logging
│   ├── audio.py             ← shared mic stream, wake word, recording, barge-in
│   ├── stt.py               ← faster-whisper
│   ├── tts.py               ← Piper + ElevenLabs
│   ├── face.py              ← InsightFace enrollment + encrypted vault
│   ├── vision.py            ← image description via Claude/Ollama
│   ├── home_assistant.py    ← REST client, discovery, name resolution
│   ├── security.py          ← confirmation + permission + audit log
│   ├── brain.py             ← Claude/Ollama tool-calling loop, streaming, fallback
│   ├── identity.py, intents.py, memory.py, resilience.py, health.py, llm.py, doctor.py
├── tests/                   ← pytest suite (no hardware needed)
├── deploy/li-ei.service     ← systemd template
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
