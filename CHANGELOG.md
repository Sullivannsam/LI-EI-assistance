# Changelog

## Windows + Docker one-click (current)

- Added Windows/Linux compatibility fixes for app launching (`os.startfile`/`explorer` on Windows, platform-aware defaults).
- Added `--chat` interactive text mode (no mic/TTS) for Docker and easy testing.
- Added confirmation text fallback for no-mic environments.
- Added Docker packaging (`Dockerfile`, `docker-compose.yml`, `.dockerignore`) with Ollama service.
- Added one-click launchers: `Start-LiEi-Docker.bat`, `Run-LiEi-Windows.bat`, `start-liei.sh`.
- Config supports `OLLAMA_HOST` / `OLLAMA_MODEL` env overrides.

## Open anything

- Added `AppLauncher` and `open_app`: launch terminal, browser, file manager,
  editor, calculator, any exact program in PATH, a local file/folder or a URL.
  One spoken confirmation, permission gate, no shell string.
- Added `open_last` plus the voice shortcut "open it for me": after research or
  a page fetch Li Ei opens the saved link in the default browser. The spoken
  request itself counts as the confirmation for this one action.
- Research/page results now keep their source URLs on the reading shelf.
- Added `apps` config section (aliases, `open_command`, `allow_path_commands`)
  and `capabilities.apps_enabled` / `app_confirm`; `app` permission domain.

## Reading consent and safe deletion

- After deep research or a page fetch Li Ei asks "Would you like me to read it
  for you?" and reads the full result only after a yes. A later "can you read
  it for me?" (or the `read_last` tool) reads the last saved result again.
- Deletion now needs **two** spoken confirmations (the normal one plus "Are you
  really sure you want to delete this?"). Other writes/commands keep one.
- Before any delete — `file_delete`, `rm`/`unlink`/`shred`/`find -delete` — Li
  Ei copies the target under a new name into `data/backups/` with a manifest.
  If the backup fails, the delete is cancelled.
- Added `list_backups`, `restore_backup` and `read_backup` tools plus voice fast
  paths for "what backups can I restore?" and "can you read it for me?".
- Restoring asks whether to read the file; an existing file is backed up first
  so a restore cannot lose newer work.
- Added config keys: `delete_confirmations`, `backup_dir`, `backups_keep`,
  `backup_max_bytes`, `read_before_confirm`.

## Local-only Li Ei

- Removed all Anthropic/Claude code, config, docs, tests and dependencies.
  No API key is required or referenced anywhere; `ANTHROPIC_API_KEY` is gone.
- Brain is local Ollama `li-ei:latest` only. Vision is local Ollama as well.
- No reply/token cap: `conversation.max_reply_words: 0` and
  `brain.ollama.max_tokens: -1`.
- Added online/offline detection with `--offline` / `--online` flags.
- Added DuckDuckGo `web_search`, `web_fetch` and multi-source `deep_research`
  with caching and graceful offline behaviour.
- Added persistent conversation history (SQLite) with `history_recent` and
  `history_search` tools.
- Added self-learning: automatic facts, research notes and reusable skills.
- Added confined coding tools (`file_read`, `list_dir`, `file_write`,
  `shell_exec`) with permission checks, spoken confirmation and audit logging.
- Wake word is now push-to-talk by default; a custom `hey_liei` ONNX model can
  be added in `models/wake/` to enable "Hey Li Ei" voice wake. No Jarvis model
  or name is used.
- Fixed openWakeWord 0.4.x API compatibility for any future custom wake model.

## Earlier

- Continuous conversation, barge-in, voice picker and Home Assistant control.
- Stability, security and speed upgrade from upstream.
