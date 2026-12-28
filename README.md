# JARVIS

A local, voice-first, proactive assistant built to run entirely on your own machine.
Brain = local Ollama models. Speech in = faster-whisper. Speech out = edge-tts / piper / SAPI.
Wake word = "hey jarvis" (openWakeWord). 57 tools/skills. Proactive engine.

```
cd C:\Users\keval\OneDrive\Desktop\jarvis
python run.py                 # full: voice + HUD + proactive
python run.py --no-hud        # terminal only
python run.py --no-voice      # typed input only (no mic, wake word, or hotkeys)
python run.py --list-tools    # list the 57 skills and exit
python run.py --selftest      # wiring + speaks a test line and exits
python run.py --no-wake       # no wake word (hotkey alt+space to talk)
```

## Features

- **Voice pipeline**: mic → VAD → wake-word spotting → faster-whisper STT → Ollama LLM → TTS playback
- **TTS backends**: Edge (cloud, natural), Piper (offline neural), SAPI (Windows built-in, always works)
  - Session-scoped fallback: a failed engine (e.g. Edge 403) is skipped for the rest of the session
- **Wake word**: "hey jarvis" via openWakeWord, with label normalization and float→PCM16 conversion
- **Tool router**: embeds the user query and tool descriptions, sends only the relevant subset (~15 of 57) to the model
- **Conversation memory**: short-term sliding window (turn-aware, keeps whole user/assistant/tool groups) + long-term vector memory with lazy embedding backfill
- **Proactive engine**: evening recaps, idle nudges, morning briefings, battery/disk/CPU watchers, gated by proactivity level
- **Console UI**: rich terminal status line + colored event stream

## Quick start

### Prerequisites

1. Install [Ollama](https://ollama.com) and pull the models:
   ```bash
   ollama pull qwen2.5:3b
   ollama pull bge-m3
   ```
   Set `OLLAMA_MAX_LOADED_MODELS=2` and `OLLAMA_KEEP_ALIVE=-1` so the chat and embedding models can stay resident together.

2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Piper voice files download automatically on first startup (or rely on SAPI):
   ```bash
   # The default voice path in config.yaml:
   # C:/Users/keval/.local/share/piper/en_US-lessac-high.onnx
   ```

### Run

```bash
python run.py                 # full assistant
python run.py --selftest      # verify wiring
python run.py --no-voice      # type instead of speak
```

## Configuration (`config.yaml`)

| Section | Key | Example | Notes |
|---|---|---|---|
| `assistant` | `name` | `"Jarvis"` | |
| | `user_name` | `"boss"` | |
| | `proactivity` | `0.6` | 0 (passive) → 1 (chatty); must be >= `proactive` level-2 gate (0.60) |
| `llm` | `host` | `"http://localhost:11434"` | Ollama endpoint |
| | `brain_model` | `"huihui_ai/llama3.2-abliterate:3b-instruct-q4_K_M"` | Tool-calling chat model |
| | `quick_model` | `"qwen2.5:1.5b"` | Lightweight background model; no longer needs to match `brain_model` |
| | `embedding_model` | `"bge-m3"` | 1024-dim embeddings |
| | `max_history_turns` | `12` | Conversation turns kept |
| `tts` | `engines` | `["edge", "piper", "sapi"]` | Priority order |
| | `piper_voice` | path to `.onnx` | Missing `.onnx` / `.onnx.json` are downloaded automatically |
| `wake` | `word` | `"hey jarvis"` | Normalized to `"hey_jarvis"` |
| | `enabled` | `true` | |
| `proactive` | `poll_seconds` | `20` | |
| | `min_quiet_seconds` | `90` | |
| | `evening_recap` | `"22:00"` | |
| `hotkeys` | `listen` | `"alt+space"` | Push-to-talk |
| | `interrupt` | `"alt+q"` | Stop speech |
| | `mute` | `"alt+m"` | Toggle mic |

Environment variables with the `JARVIS_` prefix override config keys. Known dotted leaves are matched by name (e.g. `JARVIS_LLM_BRAIN_MODEL` → `llm.brain_model`); unknown keys fall back to splitting at the first underscore.

## Architecture

| File | Purpose |
|---|---|
| `run.py` | Entrypoint + CLI flags + self-test |
| `jarvis/core/assistant.py` | Orchestrator: turn loop, warm-up, tool routing, prompt alignment |
| `jarvis/core/brain.py` | Ollama chat + embeddings (`keep_alive: -1` to keep models resident) |
| `jarvis/core/router.py` | Per-turn tool selection via embeddings |
| `jarvis/core/memory.py` | Short-term conversation + long-term vector memory |
| `jarvis/core/prompt.py` | System prompt; lists only the current turn's selected tools |
| `jarvis/audio/{tts,wake,listener,stt,vad,play}.py` | Audio pipeline |
| `jarvis/proactive/{engine,conditions}.py` | Proactive suggestions and reminders |
| `jarvis/skills/*.py` | 57 auto-registered tools |
| `jarvis/ui/{console,hud}.py` | Terminal UI + HUD overlay |

## Self-test

`python run.py --selftest` verifies:
- Ollama reachable + models listed
- Embedding dimensions
- 57 skills loaded
- Wake-word normalization (`hey jarvis` → `hey_jarvis`)
- TTS interrupt-then-speak (worker survives stop)
- Memory embedding round-trip
- `--no-voice` mode (no listener, TTS disabled)

## Testing

```bash
python -m unittest discover -s tests -v
```

23 tests cover TTS lifecycle/fallback, wake-word normalization, memory trimming/backfill, router warm-up, prompt tool alignment, config env overrides, proactivity gate, cross-drive file moves, and `--no-voice`.

## .gitignore

```
logs/
jarvis/data/memory/*.json
__pycache__/
.venv/
```

## License

Private / personal use.
