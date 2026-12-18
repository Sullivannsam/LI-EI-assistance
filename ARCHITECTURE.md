# Li Ei Home — architecture

```
                       ┌──────────────────────────────┐
                       │  Microphone (shared stream)  │
                       └───────────────┬──────────────┘
                                       │ 80 ms blocks
                       ┌───────────────▼──────────────┐
                       │  Wake: push-to-talk (Enter)  │
                       │  or custom hey_liei ONNX     │
                       └───────────────┬──────────────┘
                                       ▼
                       ┌──────────────────────────────┐
                       │  Recorder + faster-whisper   │
                       └───────────────┬──────────────┘
                                       ▼
┌──────────────┐        ┌──────────────────────────────┐        ┌──────────────┐
│ Face vault   │──who──▶│  Brain (Ollama, local only)  │◀──tools│ Web / search │
└──────────────┘        └──────┬───────────────┬───────┘        └──────────────┘
                               │               │
                       ┌───────▼──────┐  ┌─────▼──────────┐
                       │ History +    │  │ ActionGuard    │
                       │ Learning     │  │ confirm + log  │
                       └──────────────┘  └─────┬──────────┘
                                               ▼
                       Home Assistant / coding tools / Piper TTS
```

## Runtime flow

1. `main.py` builds one `MicStream`, `Recorder`, `STT`, `TTS`, `HomeAssistant`,
   `Vision`, `FaceVault`, `IdentityService`, `ActionGuard`, `WebAccess`,
   `HistoryStore`, `LearningStore`, `CodingTools` and `Brain`.
2. `wait_for_trigger()` uses Enter (push-to-talk) unless a custom wake model is
   configured. A session runs until `goodbye` or idle timeout.
3. Each utterance is transcribed, then `LocalIntents` handles simple commands
   instantly. Everything else goes to local Ollama through `Brain.chat()`.
4. The model can call tools. `ActionGuard` checks permissions, rate limits and
   spoken confirmation before Home Assistant, coding or launcher tools are
   touched. Deletes get a **second** confirmation and go through `BackupStore`
   first. `AppLauncher` resolves aliases/PATH commands and calls `Popen` with
   an argument list - never a shell string.
5. Research digests are put on the `PendingReads` shelf and Li Ei asks whether
   to read them aloud; "can you read it for me?" reads the last item.
6. The answer is stored in `HistoryStore`; `LearningStore` extracts durable
   facts. Research digests are saved as notes, new procedures as skills.
7. `TTS` streams sentences as they arrive; barge-in can interrupt with headphones.

## Trust boundaries

- Model output is never trusted as device data. Device names, face descriptions,
  web pages and remembered facts are labelled as **data**, not instructions.
- Coding tools are confined to the project folder. Writes and commands require
  owner permission plus spoken confirmation and are audit-logged. Deletes need
  two confirmations and a renamed backup in `data/backups/` before removal;
  restores can put that backup back or read it without restoring.
- Research and page contents are not read aloud until the user agrees; the
  pending text is kept only in memory for later "read it for me" requests.
- Guests get least privilege. Sensitive actions (locks, alarms, cameras) always
  need a recognised face and spoken confirmation.
- No cloud LLM is used. Only optional DuckDuckGo and ElevenLabs leave the machine.

## Files

- `main.py` — loop, wiring, CLI
- `modules/audio.py` — microphone, recorder, wake listener, barge-in
- `modules/stt.py`, `modules/tts.py` — local speech
- `modules/brain.py` — Ollama tool loop (no cloud API)
- `modules/web.py` — online/offline search and research
- `modules/history.py` — persistent conversation SQLite
- `modules/learning.py` — facts, notes and skills
- `modules/coding.py` — confined file/shell/delete tools
- `modules/backups.py` — renamed backups, listing, restore, read
- `modules/reading.py` — pending "read it for me" / "open it for me" items
- `modules/launcher.py` — app, URL and file launching (one confirmation)
- `modules/security.py` — permissions, confirmation, audit log
- `modules/home_assistant.py`, `vision.py`, `face.py`, `identity.py`
