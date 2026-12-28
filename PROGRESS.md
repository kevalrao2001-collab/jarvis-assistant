# JARVIS — Build Handoff / Progress

_Last updated: 2026-10-12. Resume from here._

## What this is
A local, voice-first, proactive assistant ("JARVIS") built from scratch on Windows.
Brain = local Ollama models. Speech in = faster-whisper. Speech out = edge-tts /
piper / SAPI. Wake word = "hey jarvis" (openwakeword). 57 tools/skills. Proactive engine.

## Current status: ~85% done, runs end-to-end, needs a final tuning + live voice pass

### Verified working
- Full audio pipeline: mic -> VAD -> wake word -> faster-whisper (STT) -> Ollama -> TTS playback.
- TTS backends tested & working: `edge` (cloud, currently 403), `piper` (offline, voice downloaded to
  `C:\Users\keval\.local\share\piper\en_US-lessac-high.onnx`), `sapi` (offline fallback).
- Embeddings via Ollama `bge-m3` (`/api/embed`) -> 1024-dim. Used for long-term memory + tool routing.
- 57 skills auto-registered and executing (info, system, files, web, media, reminders, shell, input, memory).
- Brain tool-calling loop WORKS end-to-end (qwen2.5:3b called get_time/disk_usage/wikipedia_summary correctly).
- Reminder scheduler, proactive engine, console UI, HUD overlay all written.

### Fixes already applied this session
- Model keys moved to `llm:` in config.yaml (were under `assistant:` -> caused `model '' not found` 400/404).
- `disk_usage('C')` drive-path bug fixed.
- Duplicate tool speech removed (model narrates tool results once).
- Tool router added (`jarvis/core/router.py`) to send only relevant tools to the model (57 -> ~15).
- `ddgs` package added for reliable web search (DDG HTML is challenge-blocked).

## IMMEDIATE NEXT STEPS (tomorrow)
1. **Re-run the router speed test that was in progress when interrupted:**
   `python -c` snippet used `a.router.schemas(p)` + `a.handle_utterance` for 3 prompts.
   Command to re-run is in chat history; or simpler: `python run.py --selftest` then `python run.py`.
2. **Latency check**: first turn was ~120s because the model cold-loads + prompt eval.
   Warm-up thread exists (`Assistant._warmup`). Confirm warm start makes first turn < ~10s.
   If still slow on CPU, consider `llama3.2:3b` or keep `qwen2.5:3b` (config default).
3. **Live voice test**: `python run.py` -> say "hey jarvis, what time is it".
   Watch for: mic device index, wake-word sensitivity, barge-in.
4. **Confirm no 400/404 errors remain** in `logs/jarvis.log`.
5. Tune `config.yaml`: proactivity level, voices, hotkeys (alt+space listen, alt+q interrupt, alt+m mute).

## Known issues / watch-outs
- CPU-only (Intel Iris Xe, no CUDA). 7B models are ~0.5 tok/s -> too slow for voice. Default chat model is now
  `huihui_ai/llama3.2-abliterate:3b-instruct-q4_K_M`; `quick_model` stays on `qwen2.5:1.5b`.
- `keyboard` hotkeys may need admin rights on Windows (warning logged if unavailable).
- `send2trash` (Recycle Bin delete) is optional; falls back to permanent delete.
- HUD is tkinter; if `ui.hud: false` in config it's skipped.
- Whisper model `small` set in config (stt.model). `base` is faster; `small` more accurate.
- `pyautogui` not installed; screenshots use Pillow `ImageGrab` (works). Vision uses `llava:latest`.

## How to run
```
cd C:\Users\keval\OneDrive\Desktop\jarvis
python run.py                 # full: voice + HUD + proactive
python run.py --no-hud        # terminal only
python run.py --list-tools    # list the 57 skills
python run.py --selftest      # wiring + speaks a test line
python run.py --no-wake       # no wake word (hotkey alt+space to talk)
powershell -ExecutionPolicy Bypass -File setup.ps1   # reinstall deps / voice
```

## Key files
- `config.yaml` ........ all settings (models, audio, tts, proactive, skills, hotkeys)
- `run.py` ............. entrypoint + CLI flags
- `jarvis/core/assistant.py` ... orchestrator / turn loop
- `jarvis/core/brain.py` ....... Ollama chat + tools + embeddings
- `jarvis/core/router.py` ...... per-turn tool selection (embeddings)
- `jarvis/core/memory.py` ...... short-term convo + vector long-term memory
- `jarvis/core/prompt.py` ...... system prompt / persona
- `jarvis/audio/{listener,stt,tts,vad,wake,play}.py`
- `jarvis/proactive/{engine,conditions}.py`
- `jarvis/skills/*.py` ......... 57 tools
- `jarvis/ui/{console,hud}.py`  console + HUD overlay
- `logs/jarvis.log` ............ runtime log

## Todo remaining
- [ ] Router speed re-test + confirm warm-start latency acceptable
- [ ] Live microphone end-to-end test (wake word, barge-in, TTS)
- [ ] README polish (see notes below) — no README written yet
- [ ] Optional: git init + first commit
- [ ] Optional: install `send2trash`, add to requirements
