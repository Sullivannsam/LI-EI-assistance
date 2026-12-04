# Li Ei Home — beginner setup guide

Works on **Windows and Linux** with **Python 3.11**. Everything runs on your computer except the brain API and optional ElevenLabs.

---

## 0. What you need

- A microphone (USB or built-in)
- A webcam (for face recognition)
- Speakers
- Python 3.11 installed
- A Home Assistant server on your network (setup in section 5)
- Optional: an Anthropic API key (for Claude) **or** Ollama (free, local)

Check Python:

```bash
python --version
# or on Linux: python3 --version
```

You want `Python 3.11.x`.

---

## 1. Create the project

You already have this folder. Open a terminal **inside** `LiEiHome`.

### Linux

```bash
cd ~/LiEiHome
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

You may also need system packages:

```bash
sudo apt install -y portaudio19-dev python3-dev libgl1 ffmpeg
```

For NVIDIA GPU STT later, install CUDA support for `onnxruntime` / `faster-whisper` instead of the CPU wheels.

### Windows (PowerShell)

```powershell
cd $HOME\LiEiHome
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If activation is blocked, run once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Windows notes:
- `sounddevice`, `pygame` and OpenCV work out of the box.
- If `insightface` fails to build, install Visual Studio Build Tools (C++).
- Use `python` instead of `python3` everywhere below.

---

### After installing: models, extras, and a health check

```bash
python -m pip install -r requirements-optional.txt   # recommended: better speech detection + keyring for the face key
python scripts/setup_models.py                       # downloads wake-word, Piper voice, Whisper and face models (once)
python main.py --doctor                              # checks everything and tells you exactly what to fix
```

Use **Python 3.11** for the smoothest install. `--doctor` is the first thing to run whenever something misbehaves.

---

## 2. Secrets (.env)

```bash
cp .env.example .env       # Linux
copy .env.example .env     # Windows PowerShell
```

Open `.env` in a text editor and fill in what you use:

- `ANTHROPIC_API_KEY` — required only if `brain.backend: anthropic`
- `ELEVENLABS_API_KEY` — required only if `tts.engine: elevenlabs`
- `HA_TOKEN` — required for Home Assistant control

**Never commit or share `.env`.**

---

## 3. Choose your voice

### Piper voices (free, local)

Default config uses:

```
models/piper/en_US-amy-medium.onnx
```

Download a voice from:
<https://huggingface.co/rhasspy/piper-voices/tree/main/en>

Put **both** files in `models/piper/`:

- `en_US-amy-medium.onnx`
- `en_US-amy-medium.onnx.json`

The `.json` is auto-detected. You can add as many voices as you like — drop any Piper `.onnx` + `.onnx.json` pair into `models/piper/`, then list them:

```bash
python scripts/list_voices.py
```

Use one permanently by setting `tts.voice` in `config.yaml`, or just for one run:

```bash
python main.py --voice en_US-ryan-high.onnx
```

You can also define your own named preset in `config.yaml`:

```yaml
tts:
  voice: "my_voice"
  voices:
    my_voice:
      engine: piper
      model_path: "models/piper/whatever-you-downloaded.onnx"
```

### ElevenLabs voices (optional, cloud)

Set `ELEVENLABS_API_KEY` in `.env`, then:

```bash
python scripts/list_voices.py     # lists your ElevenLabs voice ids by name
python main.py --voice elevenlabs:YOUR_VOICE_ID
```

Or add a named preset:

```yaml
tts:
  voice: "nova"
  voices:
    nova:
      engine: elevenlabs
      voice_id: "21m00Tcm4TlvDq8ikWAM"
```

This is the "component voice" idea: any voice model or voice id you want becomes selectable by name. Switch anytime without changing code. If you use a custom cloned voice in ElevenLabs, paste its voice id here.

---

## 4. Wake word

`audio.wake_models` defaults to `hey_jarvis` from openWakeWord, so out of the box **you say "Hey Jarvis"** to wake her. The engine only understands the models listed there; saying "Hey Li Ei" will not trigger it until you train a custom model (below). Wake-word model files are not included in the pip package: run `python scripts/setup_models.py` once (it also downloads the default Piper voice, the Whisper model and the face model).

To get a true custom **"Hey Li Ei"** trigger:

1. Generate synthetic training clips with openWakeWord's `scripts/generate_dataset.py` and train `hey_li_ei` using the project's training notebook.
2. Export the model as `hey_li_ei.tflite` / ONNX into the openWakeWord model cache.
3. Set in `config.yaml`:

```yaml
audio:
  wake_models: ["hey_li_ei"]
  wake_threshold: 0.5
```

Set `on_detect` debug messages via `scripts/test_wake.py` to tune the threshold: lower = more sensitive, higher = fewer false triggers.

---

## 5. Home Assistant setup (and access token)

### Install Home Assistant

Easiest options:

- **Raspberry Pi / mini PC:** Home Assistant OS from <https://www.home-assistant.io/installation/>
- **Windows/Linux Docker:**

```bash
docker run -d --name homeassistant --privileged --restart unless-stopped \
  -e TZ=Europe/London \
  -v ~/ha_config:/config \
  -v /run/dbus:/run/dbus:ro \
  --network=host \
  ghcr.io/home-assistant/home-assistant:stable
```

Then open <http://homeassistant.local:8123> (or `http://<pi-ip>:8123`) and finish the onboarding.

### Get a long-lived access token

1. Log into Home Assistant in the browser.
2. Click your **username** at the bottom of the sidebar.
3. Scroll to **Long-lived access tokens**.
4. Click **Create Token**, name it `Li Ei Home`, copy it.
5. Paste it into `.env` as:

```env
HA_TOKEN=eyJhbGciOi...your-token...
```

### Configure the URL

In `config.yaml`:

```yaml
home_assistant:
  url: "http://homeassistant.local:8123"
```

Use the real IP if mDNS does not resolve, e.g. `http://192.168.1.50:8123`.
If you use HTTPS with a self-signed certificate, set `verify_ssl: false`.

The assistant calls `GET /api/states` first, so it sees your lights, climate, switches, scenes, and cameras by their real entity ids.

---

## 6. Choose the brain

### Option A — Claude API (default)

Already set in `config.yaml`:

```yaml
brain:
  backend: anthropic
  anthropic:
    model: claude-sonnet-5-5
```

The old `claude-3-5-sonnet-20241022` name is retired and fails; `python main.py --doctor` warns about it. Add `ANTHROPIC_API_KEY` to `.env`. For faster, friend-like replies you can use the smaller model:

```yaml
brain:
  anthropic:
    model: claude-haiku-5-5   # quicker and cheaper; very good for voice
```

### Option B — free local Ollama

Install Ollama from <https://ollama.com>, then:

```bash
ollama pull li-ei:latest        # or any tool-capable model
ollama serve                    # keep running
```

Change `config.yaml`:

```yaml
brain:
  backend: ollama
  ollama:
    host: "http://127.0.0.1:11434"
    model: "li-ei:latest"
```

For camera descriptions, use a vision model:

```yaml
vision:
  backend: ollama
  ollama_model: llava:latest
```

Then `ollama pull llava:latest`.

To switch back, set `backend: anthropic` again. Nothing else changes.

---

## 7. Permissions

`config.yaml` defines defaults:

- **Guest** → lights, switches, climate, some scenes; no locks or alarm.
- **Owner** → everything, with spoken confirmation for locks/alarm/camera-disabling.

When you enroll a person by name, you can add a section for them:

```yaml
permissions:
  spouse:
    allow_domains: ["light", "switch", "scene", "climate"]
    deny_services: ["lock.*", "alarm_control_panel.*"]
```

Service patterns use `fnmatch`, so `lock.*` covers all lock services.

---

## 8. Enroll faces

Start the app's environment, then run:

```bash
python scripts/enroll_face.py samm
python scripts/enroll_face.py spouse
```

Look at the camera while it captures frames. Check with:

```bash
python scripts/enroll_face.py --list
```

Face embeddings are stored **encrypted** in `data/faces/faces.enc`. The encryption key is kept, in order of preference, in the `FACE_VAULT_KEY` environment variable, in your operating system's keyring (install `keyring` from `requirements-optional.txt`; an old `secret.key` file is moved there automatically), or as a last resort in `data/faces/secret.key` (a warning is shown, because anyone who can copy `data/faces` then gets both). **Back the key up**: losing it means re-enrolling. The vault is written atomically and a `faces.enc.bak` copy is kept.

Add your name to `security.owners` in `config.yaml` so you get owner permissions; other enrolled people get `permissions.member` (no locks/cameras). Calibrate recognition with `python scripts/test_face.py`.

Unknown faces become **Guest** automatically.

---

## 9. Run it — continuous conversation

```bash
python main.py
```

Say your wake word **once** (e.g. "Hey Li Ei"). After that the microphone stays open: just talk normally, like with a friend. Li Ei answers quickly, keeps the context, and you can talk over her reply to interrupt it (barge-in). Say **"goodbye"**, **"bye"**, or **"that's all"** to end the session and return to wake-word mode.

Try:

> turn on the kitchen light  
> set it to 22 degrees  
> what do you see on the front door camera?  
> activate movie time  
> actually, turn it off again

Notice the follow-up ("actually, turn it off again") needs no wake word — that's the point.

Useful flags:

```bash
python main.py --voice nova                   # pick a voice for this run
python main.py --wake-every-time              # old mode: wake word for every turn
python main.py --once                         # one exchange then exit
python main.py --text "turn off the lights"   # no mic, prints instead of speaking
python main.py --no-tts                       # debug without speakers
```

Tune the feel in `config.yaml`:

```yaml
conversation:
  mode: "continuous"
  idle_timeout_seconds: 25   # return to wake mode after silence
  barge_in: false            # interrupt Li Ei mid-sentence (use headphones; see troubleshooting)
  max_reply_words: 60        # shorter = quicker to speak
audio:
  silence_duration: 0.8      # shorter = faster turn-taking
stt:
  model: "base.en"           # tiny.en is fastest but makes more mistakes
```

---

## 10. Test each module separately

Run these one at a time while your venv is active:

| Module | Command | What you should see |
|---|---|---|
| Microphone | `python scripts/test_mic.py` | Device list, RMS > 0.001, playback of your voice |
| Wake word | `python scripts/test_wake.py` | `DETECTED: hey_jarvis` when you say it |
| STT | `python scripts/test_stt.py` | Your words printed back |
| TTS | `python scripts/test_tts.py hello there` | Spoken sentence |
| Voices | `python scripts/list_voices.py` | All selectable voices |
| Voice swap | `python scripts/test_tts.py --voice nova hello` | Different voice speaks |
| Home Assistant | `python scripts/test_ha.py` | Full device list |
| HA action | `python scripts/test_ha.py light.turn_on light.living_room` | Light turns on |
| Vision | `python scripts/test_vision.py camera.front_door "Who is there?"` | Description |
| Brain/tools | `python scripts/test_brain.py "list my devices"` | Answer using real entities |
| Face | `python scripts/enroll_face.py samm` then `--list` | Name appears |

Test the safety layer by asking the assistant to lock a door: it must ask for spoken confirmation and log the result in `data/logs/actions.log`.

---

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `portaudio` / `sounddevice` error on Linux | `sudo apt install portaudio19-dev` then reinstall requirements |
| `pip install` fails on `openwakeword` / `tflite-runtime` | Use **Python 3.11** (tflite-runtime has no wheels for 3.12+ on Linux) |
| Wake word error / models missing | `python scripts/setup_models.py` (downloads the models the pip package does not include) |
| Anything unclear | `python main.py --doctor` checks every part and says what to fix |
| Wake word never fires | Lower `audio.wake_threshold`; run `test_wake.py`; check mic RMS |
| Wake word fires constantly | Raise threshold to 0.6–0.7; use a better mic |
| `faster-whisper` is slow | Use `tiny.en` or `small.en`, `compute_type: int8` |
| Piper model not found | Download both `.onnx` and `.onnx.json` into `models/piper/` |
| No sound from pygame | Check default output device; on Linux install `libsdl2-mixer-2.0-0` |
| `HA_TOKEN` empty / 401 | Re-copy long-lived token into `.env`, restart the app |
| `homeassistant.local` not resolving | Use the IP address in `home_assistant.url` |
| Camera snapshot 404 | Confirm entity id is `camera.xxx` and camera integration is enabled |
| InsightFace install fails | Install C++ build tools (Windows) or `python3-dev` (Linux) |
| Face vault decrypt error | Face recognition is disabled but the vault is **not** overwritten. Restore the matching key (`FACE_VAULT_KEY`, keyring, or `secret.key`) or `faces.enc.bak`; only if it is lost, delete `faces.enc` and re-enroll |
| Claude 401 / quota | Check `ANTHROPIC_API_KEY`, or switch `brain.backend` to `ollama` |
| Ollama tool calls ignored | Use a model trained for function calling; plain chat models will just answer in text |
| Voice name not found | Run `python scripts/list_voices.py`; use the exact name, filename, or `elevenlabs:ID` |
| Li Ei interrupts / answers herself | Leave `conversation.barge_in: false`, or use headphones / a speakerphone with echo cancellation. Barge-in now measures her own echo and needs you to be 2.5x louder |
| Li Ei did not hear the first words | Fixed: one shared microphone stream is used. If it persists, run `test_mic.py` and check `audio.device_index` |
| "I can't reach my brain" | Internet/API outage. Set `brain.fallback_backend: ollama` for an automatic local fallback; simple commands ("turn on the kitchen light") already work offline |
| Assistant seems frozen | Set `health.exit_on_stall: true` and run it under systemd (`deploy/li-ei.service`) so it restarts itself; `python scripts/healthcheck.py` shows its state |
| Replies feel slow | Use `claude-haiku-5-5`, `stt.model: tiny.en`, lower `audio.silence_duration`, lower `conversation.max_reply_words`, or switch to `brain.backend: ollama` with a fast model |
| She waits for wake word every time | `conversation.mode` is `wake`; set it to `continuous`, or remove `--wake-every-time` |

General debugging order: mic → wake → STT → TTS → HA → brain → face.

---

## 12. Future upgrades

Ideas to add after the base system works:

- **Mobile app** — FastAPI backend + Flutter/React Native front end for push-to-talk and status.
- **Multi-room microphones** — several Raspberry Pi mic nodes streaming 16 kHz PCM over WebSocket to one central brain, with voice source tracking.
- **Emotion detection** — small local model (e.g. `emotion-ferplus` via ONNX) on the wake-frame; adapt tone and responses.
- **Local wake-word training** — record your own "Hey Li Ei" clips and fine-tune openWakeWord for fewer false triggers.
- **Speaker diarization** — combine face ID with voice embeddings so the person is known even off-camera.
- **Presence-aware scenes** — trigger scenes from face recognition plus HA device tracker.
- **Offline-only mode** — switch everything (brain, TTS, vision) to local models and unplug the API keys.
- **Audit dashboard** — simple web page charting `actions.log` decisions and denials.
