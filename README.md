# Li Ei Home

A private, local-first voice assistant for your computer. She remembers your
past conversations, learns from them, searches and researches the web when you
are online, keeps working when you are offline, and can read, write and run code
inside her own project. No cloud AI key, no subscription.

## Features

1. **Online or offline** — local Ollama model `li-ei:latest` is the brain.
   `python main.py --offline` forces local-only; `--online` or config
   `capabilities.online: auto` enables web tools. Replies have **no token or
   word limit**.
2. **Web search and deep research** — DuckDuckGo search, page fetch and a
   multi-source research digest, with caching. Offline failures degrade
   gracefully instead of hanging. After a search she asks **"Would you like me
   to read it for you?"** and only reads the full result if you say yes. If you
   say **"open it for me"**, she opens the saved link in your browser.
3. **Memory and history** — every exchange is stored in SQLite and searched by
   keyword, so Li Ei remembers past chats across restarts.
4. **Self-learning** — facts are extracted from conversation, research results
   are saved as notes, and reusable procedures are saved as skills.
5. **Coding tools and safe deletion** — read files, list folders, write files
   and run shell commands inside the project. Writes and commands need owner
   permission and spoken confirmation. **Deleting is special:** Li Ei asks a
   second time ("Are you really sure you want to delete this?") and makes a
   renamed backup **before** deleting. Ask "what backups can I restore?" then
   "restore backup 1"; she will offer to read the restored file for you, or you
   can say "can you read it for me?". Everything is audit-logged.
6. **Home Assistant control** — lights, climate, switches, scenes, cameras and
   generic services, with permissions, confirmation and an action log.
7. **Open apps and files** — "open the terminal", "open the browser", "open
   the file manager", any program in your PATH, a local file/folder, or a URL.
   One spoken confirmation; no shell injection.
8. **Face recognition** — encrypted local face vault, greet known people,
   guests stay limited.
9. **Speech** — local faster-whisper STT and Piper voices (or optional
   ElevenLabs). Voice wake needs a custom `hey_liei` ONNX model; until one is
   installed Li Ei uses push-to-talk (press Enter).

**Read this first:** [SETUP.md](SETUP.md). **Design:** [ARCHITECTURE.md](ARCHITECTURE.md).

## Run

```bash
python main.py                 # push-to-talk: press Enter to talk
python main.py --chat --no-tts --no-face   # text chat (works on Windows/Docker)
python main.py --offline       # force local-only
python main.py --online        # allow web search/research
python main.py --text "hello" --no-tts --no-face
python main.py --doctor        # check the setup
```

Try saying: "research local Piper voices", then "yes, read it", then "open it
for me". Also try "open the terminal", "can you read it for me?", "what backups
can I restore?" or "restore backup 1".

## One-click install (Docker)

Best for trying Li Ei quickly on Windows/macOS/Linux (text chat mode).

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/).
2. Windows: double-click **`Start-LiEi-Docker.bat`**. Linux/macOS: run `./start-liei.sh`.
3. Docker starts Ollama, pulls the model (if available), then opens Li Ei text chat.

Manual:

```bash
docker compose up -d --build ollama
docker compose run --rm ollama-pull
docker compose run --rm --build li-ei
```

Notes:
- Docker text chat works everywhere. Real microphone/speaker voice mode is best run natively (Linux supports Docker audio passthrough; Windows Docker Desktop does not).
- The default model is `li-ei:latest` (your local custom model). For a friend without it, set `LI_EI_MODEL` to a model they have (e.g. `llama3.2`) and update `brain.ollama.model` in `config.yaml`, or import your Li Ei model into Ollama first.

## Native Windows run

Double-click **`Run-LiEi-Windows.bat`** (needs Python 3.11+). It creates a venv, installs deps, and starts text chat. For voice on Windows, use:

```bat
.venv\Scripts\activate
python main.py --push-to-talk --no-face
```

Say `goodbye` to end a conversation session. `Ctrl-C` stops cleanly.

## Config and secrets

One file: `config.yaml`. Secrets go in `.env` (see `.env.example`). There is
**no Anthropic API key** anywhere in this project. Optional secrets are
`HA_TOKEN`, `ELEVENLABS_API_KEY` and `FACE_VAULT_KEY`.

## Privacy

Web search, STT, face recognition, Piper TTS and Ollama all run on your machine
except DuckDuckGo requests when you explicitly allow online mode. Home
Assistant traffic stays on your network. Li Ei never calls a cloud LLM.

## Tests

```bash
python -m pytest tests -q
```
