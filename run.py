"""JARVIS launcher.

    python run.py                 # full assistant (voice + HUD + proactive)
    python run.py --no-hud        # terminal only
    python run.py --no-voice      # typed input only (debug)
    python run.py --list-tools    # print skill schemas and exit
    python run.py --selftest      # checks audio + brain wiring and exits
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from jarvis.config import load_config
from jarvis.logging_setup import get_logger, setup_logging


def main() -> int:
    ap = argparse.ArgumentParser(prog="jarvis", description="Local voice-first assistant")
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--no-hud", action="store_true", help="disable the HUD overlay")
    ap.add_argument("--no-console", action="store_true", help="disable rich console UI")
    ap.add_argument("--no-voice", action="store_true", help="typed input only")
    ap.add_argument("--no-wake", action="store_true", help="push-to-talk only (no wake word)")
    ap.add_argument("--list-tools", action="store_true", help="list loaded skills and exit")
    ap.add_argument("--selftest", action="store_true", help="run a wiring self-test")
    ap.add_argument("--model", default=None, help="override the brain model")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    import logging
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    log = get_logger("main")

    config = load_config(args.config)
    if args.no_hud:
        config.raw()["ui"]["hud"] = False
    if args.no_console:
        config.raw()["ui"]["console"] = False
    if args.no_voice:
        config.raw()["ui"]["hud"] = False
        config.raw()["wake"]["enabled"] = False
    if args.no_wake:
        config.raw()["wake"]["enabled"] = False
    if args.model:
        config.raw()["llm"]["brain_model"] = args.model

    from jarvis.core.assistant import Assistant
    assistant = Assistant(config, voice=not args.no_voice)

    if args.list_tools:
        for t in assistant.registry.all():
            print(f"{t.name}: {t.description[:90]}")
            print("   params:", json.dumps(t.parameters.get("properties", {})))
        return 0

    if args.selftest:
        return _selftest(assistant, log)

    try:
        assistant.start()
    except RuntimeError as exc:
        print(f"\n[!] {exc}\n")
        return 2

    from jarvis.ui.console import ConsoleUI
    if assistant.ui:
        assistant.ui.banner(tools=len(assistant.registry.all()),
                            models=[m.get("name") for m in assistant.brain.models()[:6]],
                            voice=not args.no_voice)
    log.info("ready. Type after the 'You ›' prompt or use voice. Press Ctrl+C to quit.")
    try:
        assistant.run_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # A second Ctrl+C during shutdown must not crash with a traceback.
        try:
            assistant.shutdown()
        except KeyboardInterrupt:
            pass
    return 0


def _selftest(assistant, log) -> int:
    ok = True
    print("== JARVIS self-test ==")
    print(f"brain reachable : {assistant.brain.ping()}")
    print(f"brain models    : {[m.get('name') for m in assistant.brain.models()[:8]]}")
    try:
        vec = assistant.brain.embed_text(["hello world"])
        print(f"embeddings      : dims={len(vec[0]) if vec and vec[0] else 0}")
    except Exception as exc:
        ok = False
        print(f"embeddings      : FAIL {exc}")
    print(f"skills loaded   : {len(assistant.registry.all())}")
    print("skill names     :", ", ".join(assistant.registry.names()))

    # --- wake-word normalization -------------------------------------
    from jarvis.audio.wake import WakeWord
    norm = WakeWord._normalize("hey jarvis")
    print(f"wake normalize  : 'hey jarvis' -> {norm}"
          f" {'OK' if norm == 'hey_jarvis' else 'FAIL'}")
    ok = ok and norm == "hey_jarvis"

    # --- TTS interrupt then speak again ------------------------------
    print("tts interrupt   : ", end="", flush=True)
    # Force piper-only for a fast, deterministic interrupt test
    orig_engines = list(assistant.config.tts.engines)
    assistant.config.tts.engines = ["piper"]
    assistant.tts._engine_cache.clear()
    assistant.tts._dead_engines.clear()
    assistant.tts.start()
    assistant.tts.speak("self test interrupt check")
    time.sleep(0.6)
    assistant.tts.stop()
    worker_alive = assistant.tts._thread is not None \
        and assistant.tts._thread.is_alive()
    assistant.tts.speak("speak after interrupt")
    spoken = assistant.tts.wait_until_done(20)
    # restore engine config
    assistant.config.tts.engines = orig_engines
    assistant.tts._engine_cache.clear()
    assistant.tts._dead_engines.clear()
    print(f"worker survived={worker_alive} spoken={spoken}"
          f" {'OK' if worker_alive and spoken else 'FAIL'}")
    ok = ok and worker_alive and spoken

    # --- memory embedding round-trip ---------------------------------
    print("memory round-trip: ", end="", flush=True)
    import tempfile
    from jarvis.config import Config
    from jarvis.core.memory import MemoryStore
    with tempfile.TemporaryDirectory() as tmp:
        test_cfg = Config(dict(assistant.config.raw()))
        test_cfg.raw()["memory"]["data_dir"] = tmp
        store = MemoryStore(test_cfg)
        store.remember("the secret code is blue tiger", category="event")
        hits = store.semantic_search("secret code",
                                     assistant.brain.embed_text, topk=4)
        print(f"{hits} {'OK' if hits else 'FAIL'}")
        ok = ok and bool(hits)

    # --- --no-voice mode ---------------------------------------------
    print("no-voice mode   : ", end="", flush=True)
    from jarvis.core.assistant import Assistant
    no_voice_cfg = Config(dict(assistant.config.raw()))
    no_voice = Assistant(no_voice_cfg, voice=False)
    tts_ok = not no_voice.tts.enabled
    listener_ok = no_voice.listener is None
    no_voice.shutdown()
    print(f"tts disabled={tts_ok} no listener={listener_ok}"
          f" {'OK' if tts_ok and listener_ok else 'FAIL'}")
    ok = ok and tts_ok and listener_ok

    tts_engine = None
    for eng in assistant.config.tts.engines:
        if eng == "sapi":
            tts_engine = "sapi"
        elif eng == "piper":
            import os
            if os.path.exists(assistant.config.resolve("tts.piper_voice", "") or ""):
                tts_engine = "piper"
                break
    print(f"tts engine      : {tts_engine} (network={'yes' if assistant.tts._test_net() else 'no'})")
    print("speaking a test line...")
    assistant.tts.start()
    assistant.tts.speak("Self test complete. I am Jarvis, and I am online.")
    assistant.tts.wait_until_done(30)
    print("== done ==")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
