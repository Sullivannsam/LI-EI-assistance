# Li Ei Home — setup

## 1. Requirements

- Python 3.11+ (3.14 works), Linux or Windows
- [Ollama](https://ollama.com) running locally with the model `li-ei:latest`
- A microphone; speakers/headphones optional (`--no-tts` prints replies)

### Quick install

- **Windows (native):** double-click `Run-LiEi-Windows.bat`.
- **Windows/macOS/Linux (Docker, text chat):** double-click `Start-LiEi-Docker.bat` or run `./start-liei.sh`.
- Docker uses `OLLAMA_HOST=http://ollama:11434` automatically; native runs use `http://127.0.0.1:11434` unless you set `OLLAMA_HOST`.

```bash
python -m pip install -r requirements.txt
ollama pull li-ei:latest
```

## 2. Configure

Copy `.env.example` to `.env` and fill in only what you use:

```
HA_TOKEN=            # Home Assistant long-lived token (optional)
ELEVENLABS_API_KEY=  # only for the optional "nova" cloud voice
FACE_VAULT_KEY=      # optional face-vault encryption key
```

There is **no Anthropic API key** — Li Ei uses only the local Ollama model.

`config.yaml` is the single config file. Important sections:

- `assistant.name: "Li Ei"` — her name.
- `brain.backend: "ollama"`, `brain.ollama.model: "li-ei:latest"` — local brain.
- `conversation.max_reply_words: 0` and `brain.ollama.max_tokens: -1` — no limits.
- `capabilities.online: auto | online | offline` — web access.
- `capabilities.history_enabled`/`auto_learn`/`coding_enabled` — memory, learning, code.
- `audio.wake_models: []` — push-to-talk. Add `["hey_liei"]` once you have a
  custom wake model file at `models/wake/hey_liei.onnx` trained on "Hey Li Ei".

## 3. Run

```bash
python main.py --doctor
python main.py                 # press Enter to talk
python main.py --offline
python main.py --online
python main.py --text "what time is it" --no-tts --no-face
```

The first local answer loads the Ollama model; later turns are fast.

## 4. What Li Ei can do

- **Remember** — all chats are stored in `data/history/conversations.db`.
  Ask "what did we talk about yesterday" or use `history_search`.
- **Learn** — facts like "I prefer 24 degrees" are saved automatically for
  recognised people. Research results become notes; procedures become skills.
- **Research** — ask a question that needs current information while online.
  She searches several sources, saves the digest, then asks **"Would you like
  me to read it for you?"** If you say no she only says she saved it. Later,
  "can you read it for me?" reads the last result without searching again.
- **Code** — she can read files and run commands in the project. For writes and
  commands she needs owner permission and a spoken "yes".
- **Control home** — Home Assistant devices with permissions and confirmation.
- **Open things** — say "open the terminal", "open the browser", "open the file
  manager", "open kitty" (any program in your PATH), "open ~/notes.txt" or a
  URL. Li Ei asks once, then launches it without a shell. After research, "open
  it for me" opens the link she found in your default browser (no extra prompt
  — your request is the confirmation). Edit the `apps:` section of
  `config.yaml` to change the names and commands she knows.

### Delete safety and restore

Deleting is deliberately slower than other actions:

1. You say "delete notes.txt".
2. Li Ei asks "Delete notes.txt? Please say yes or no."
3. After "yes", she asks "Are you really sure you want to delete notes.txt?
   I will back it up first so you can restore it."
4. Only after a second "yes" does she **copy the file under a new name** into
   `data/backups/` (for example `001-notes.txt-20261215-203000`) and then
   delete the original. Refuse either check and nothing happens.
5. Say "what backups can I restore?" — she lists the backups with numbers.
6. Say "restore backup 1" — she restores it to the original location and asks
   "Would you like me to read it for you?" You can also say "can you read it
   for me?" at any time to hear the last research result or restored file.

`delete_confirmations`, `backup_dir`, `backups_keep`, `backup_max_bytes` and
`read_before_confirm` in `capabilities` control this behaviour.

## 5. Models

```bash
python scripts/setup_models.py
python scripts/list_voices.py
python scripts/test_mic.py
```

If Piper is missing, install `piper-tts` and download a voice into
`models/piper/`. Without Piper use `--no-tts`; replies still print.

## 6. Troubleshooting

| Symptom | Fix |
| --- | --- |
| "My local brain isn't responding" | Start Ollama; `ollama list` must show `li-ei:latest` |
| Web results empty | Network offline or `--offline`; local memory still works |
| No spoken replies | Install Piper voice or use `--no-tts` |
| Wake word not "Hey Li Ei" | No custom model; use push-to-talk or train `hey_liei` |
| HA unavailable | Add `HA_TOKEN` to `.env` |

## 7. Tests

```bash
python -m pytest tests -q
```

All tests are hardware-free and use local fakes — no API key is needed.
