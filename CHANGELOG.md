# Changelog

## stability-upgrade

### Bugs that stopped it working on a clean install
- `requirements.txt` required `openWakeWord>=0.6.1`, which does not exist (latest is 0.6.0): `pip install -r requirements.txt` failed. Fixed, upper bounds added, unused `rich` removed. Verified to resolve on Python 3.11 for Windows, macOS and Linux.
- `from openWakeWord import Model` -> the package is `openwakeword` (lowercase). `inference_framework="onnxruntime"` is not a valid value (`"onnx"`). The models are not shipped in the pip package and were never downloaded. Wake word could not have started.
- Piper: `voice.synthesize(text, length_scale=...)` raises `TypeError` on piper-tts >= 1.3 (`syn_config=SynthesisConfig(...)` is required).
- Anthropic: `temperature=` is rejected by the current SDK (and `anthropic>=0.49.0` had no upper bound), so every chat call would crash on a fresh install. The default model `claude-3-5-sonnet-20241022` is retired.
- An empty model reply was stored in history; the API rejects empty messages, so every later request failed.

### Behavior bugs
- The idle timeout was never enforced: once woken, the assistant never returned to wake-word mode.
- "Hello <name>" was spoken on **every** utterance; the webcam was opened for every sentence.
- Wake word, every recording and barge-in each opened/closed their own microphone stream (lost first words, device-busy errors). Now one shared stream with auto-reconnect.
- The main loop had no back-off after errors (tight crash loop) and speech failures were swallowed silently.
- Confirmation used substring matching ("no" matched "know", "yes" matched "yesterday"). Now whole words, denial wins.
- `actions.log` was written by two different writers in different formats and never rotated.
- Fuzzy device matching could pick the wrong entity (e.g. a sensor whose name contained "light") and silently chose between ambiguous matches. Now domain-aware, and asks when ambiguous.
- `enroll_face.py --delete` printed `None`.

### Security
- Every enrolled person was effectively **owner**. Now: guest / member / owner tiers (`security.owners`).
- Face-vault key lived next to the vault. Now env var > OS keyring > file (with warning); atomic writes + backup; an unreadable vault is never overwritten and no longer crashes startup.
- Face match now votes over several frames, requires detection quality/size, a similarity margin, and a stricter default threshold (0.42). Sensitive actions re-check identity.
- Prompt-injection hardening for device names, camera images and memory; guests cannot write memory; dangerous HA domains blocked; entity ids validated before use in URLs; climate setpoints range-checked; action rate limit.

### New / smarter
- Streaming replies spoken sentence by sentence; local fast path for simple commands (works offline); optional Ollama fallback with circuit breaker; prompt caching; areas ("kitchen light"); live state tool; generic guarded service tool (fans, covers, media players, locks); long-term facts in the prompt; Whisper hallucination filter; WebRTC VAD (optional); `--doctor`, `--push-to-talk`, heartbeat + `healthcheck.py`, systemd unit, `setup_models.py`, `test_face.py` calibration tool.
- 100 automated tests (`python -m pytest`, no hardware needed) and a ready-to-enable GitHub Actions workflow (`deploy/github-actions-tests.yml`).

### Behavior changes to be aware of
- Barge-in is **off** by default (without headphones the mic hears her own voice).
- `security.owners` must contain your enrolled name to keep owner rights (default `["samm"]`).
- Wake-word default is still the `hey_jarvis` model: say "Hey Jarvis".
- The "Yes?" after the wake word is now an instant beep (`audio.wake_sound: voice` restores it).
