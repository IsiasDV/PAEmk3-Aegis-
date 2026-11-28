"""Aegis entry point.

Supports:
- --offline --scripted: Phase 2 gate (3 scripted LLM prompts)
- --soak N: Phase 7 gate (integration loop for N seconds)
- --agent: Mark 3 agent mode (terminal chat with tool-calling loop)
"""

from __future__ import annotations

import argparse
import os
import sys

from brain.agent_loop import AgentLoop
from brain.agent_voice_bridge import AgentVoiceBridge
from brain.llm_interface import LLMInterface
from brain.prompt_templates import SYSTEM_PROMPT, scripted_prompt
from brain.voice_runtime import VoiceRuntime
from core.config import Config
from core.event_bus import EventBus
from core.kill_switch import get_kill_switch, engage_kill_switch, disengage_kill_switch
from core.logging_setup import setup_runtime_logging
from memory.db import MemoryDB
from tools.registry import ToolRegistry
from tools.safe_tools import register_all, setup as tools_setup
from interfaces.web_server import WebInterface
from display.monitor_display import MonitorDisplay


def _resolve_path(path_str: str | None, config_path: str) -> str | None:
    """Resolve a config path relative to the config file directory if needed."""
    if path_str is None:
        return None
    path_str = str(path_str)
    if os.path.isabs(path_str):
        return path_str
    config_dir = os.path.dirname(os.path.abspath(config_path))
    return os.path.abspath(os.path.join(config_dir, path_str))


SCRIPTED_PROMPTS = [
    "What are you?",
    "Describe what you can do right now.",
    "Say hello in one sentence.",
]


def _show_gui_error(message: str) -> None:
    """Show a visible error dialog when running in GUI mode (windowed exe hides console)."""
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Aegis — startup error", message)
        root.destroy()
    except Exception:
        # Fall back to console output when no display is available.
        print(message)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aegis — local live-interactive AI agent")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Enforce fully offline operation (no network at runtime)",
    )
    parser.add_argument(
        "--scripted",
        action="store_true",
        help="Run 3 scripted prompts through the LLM and exit (Phase 2 gate)",
    )
    parser.add_argument(
        "--soak",
        type=float,
        default=0.0,
        help="Run integration loop for N seconds then exit (Phase 7 gate)",
    )
    parser.add_argument(
        "--agent",
        action="store_true",
        help="Run Mark 3 agent mode: terminal chat with tool-calling loop",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Run Mark 3 agent in the Tkinter desktop GUI (Phase 8+ GUI surface)",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Also start the web interface (HTTP API + WebSocket + chat UI)",
    )
    parser.add_argument(
        "--web-only",
        action="store_true",
        help="Run only the web interface (no terminal chat)",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Start the second-monitor display window",
    )
    parser.add_argument(
        "--kill-switch",
        choices=["engage", "disengage", "status"],
        help="Engage, disengage, or check the global kill switch, then exit",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml",
    )
    return parser


def run_scripted(cfg: Config, offline: bool, config_path: str = "config.yaml") -> int:
    """Run 3 scripted prompts through the local LLM and print responses."""
    if offline:
        print("[offline] enforced — no network access")

    model_path = _resolve_path(cfg.get("llm.model_path"), config_path)
    if not model_path:
        print("ERROR: llm.model_path not set in config.yaml")
        return 1

    llm = LLMInterface(
        model_path=str(model_path),
        max_tokens=int(cfg.get("llm.max_tokens", 256)),
        temperature=float(cfg.get("llm.temperature", 0.7)),
    )
    print(f"[brain] loading model: {llm.model_name} ({llm.model_size_mb:.1f} MB)")
    llm.load()

    print(f"[brain] system: {SYSTEM_PROMPT[:80]}...\n")
    for i, prompt_text in enumerate(SCRIPTED_PROMPTS, 1):
        full_prompt = scripted_prompt(i, prompt_text)
        response = llm.generate(full_prompt)
        print(f"--- Prompt {i}: {prompt_text}")
        print(f"Response: {response.strip()}\n")

    print("[brain] scripted run complete — model answered 3 scripted prompts")
    return 0


def run_agent(
    cfg: Config,
    start_web: bool = False,
    start_display: bool = False,
    offline: bool = False,
    config_path: str = "config.yaml",
) -> int:
    """Run Mark 3 agent mode: terminal chat with tool-calling loop.

    If start_web is True, also launches the FastAPI web server in a
    background thread so terminal and web interfaces share the same
    AgentLoop and conversation memory.

    If start_display is True, launches the second-monitor display window.

    If offline is True, disables agent-initiated internet access.
    """
    print("Aegis Mark 3 — Agent Mode")
    print("Type your message and press Enter. Type 'q' to quit, 'help' for info.")
    print("-" * 60)

    logger = setup_runtime_logging()
    logger.info("Agent mode starting (web=%s, display=%s)", start_web, start_display)

    # Start global kill-switch listener
    ks = get_kill_switch()
    ks.start()

    # Load LLM
    model_path = _resolve_path(cfg.get("llm.model_path"), config_path)
    if not model_path:
        print("ERROR: llm.model_path not set in config.yaml")
        return 1

    llm = LLMInterface(
        model_path=str(model_path),
        max_tokens=int(cfg.get("llm.max_tokens", 512)),
        temperature=float(cfg.get("llm.temperature", 0.7)),
    )
    print(f"[brain] loading model: {llm.model_name} ({llm.model_size_mb:.1f} MB)")
    llm.load()

    # Set up tools
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory", "aegis.db")
    db = MemoryDB(db_path)

    config_dict = dict(cfg._data) if hasattr(cfg, '_data') else {}
    if offline:
        config_dict["internet"] = {"enabled": False}
    tools_setup(config_dict, memory_db=db)

    registry = ToolRegistry()
    register_all(registry)
    print(f"[tools] registered {len(registry.tool_names)} tools: {', '.join(registry.tool_names)}")

    # Create shared agent loop
    event_bus = EventBus()
    agent = AgentLoop(cfg, llm, registry, event_bus, db)

    # Voice subsystem — wire runtime + bridge into the agent when enabled
    voice_cfg = config_dict.get("voice", {}) if isinstance(config_dict, dict) else {}
    voice = VoiceRuntime.from_config(config_dict, dim=64) if voice_cfg.get("enabled", False) else None
    bridge = AgentVoiceBridge(agent=agent, voice=voice) if voice is not None else None
    agent.bridge = bridge
    if voice is not None:
        logger.info("Voice subsystem enabled: %s", voice.status())

    # Start web interface if requested
    if start_web:
        web_cfg = cfg.get("web", {}) if isinstance(cfg, dict) else {}
        host = str(web_cfg.get("host", "127.0.0.1"))
        port = int(web_cfg.get("port", 8765))
        web_iface = WebInterface(agent, cfg)
        web_iface.start(host=host, port=port)

    # Start monitor display if requested
    if start_display:
        display = MonitorDisplay(cfg)
        display.set_status("Agent running — terminal + web active")
        display.add_log("Agent started")
        display.start()
        print("[display] Second-monitor display started")

    print("[agent] ready. Type your message below.\n")

    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except EOFError:
                print("\n[agent] EOF received — shutting down")
                break

            if not user_input:
                continue
            if user_input.lower() in ("q", "quit", "exit"):
                print("[agent] goodbye")
                break
            if user_input.lower() == "help":
                print("Commands:")
                print("  q/quit/exit  - quit the agent")
                print("  help         - show this help")
                print("  status       - show agent status")
                print("  clear        - clear conversation history")
                print("  tools        - list available tools")
                print("  Any other text - send to the agent for processing")
                continue
            if user_input.lower() == "status":
                st = bridge.status() if bridge is not None else agent.status()
                st["kill_switch"] = ks.is_engaged()
                print(f"[agent] steps/turn={st['max_steps']}, messages={st['conversation_length']}, "
                      f"tools={st['tools']}, llm_loaded={st['llm_loaded']}, "
                      f"pending_confirmation={st['pending_confirmation']}, "
                      f"kill_switch={st['kill_switch']}")
                continue
            if user_input.lower() == "clear":
                agent.clear_conversation()
                print("[agent] conversation cleared")
                continue
            if user_input.lower() == "tools":
                for t in registry.list_tools():
                    print(f"  {t['name']}: {t['description']} (destructive={t.get('destructive', False)})")
                continue

            # Run the agent turn (voice recording hook via bridge when present)
            print("Agent: ", end="", flush=True)
            response = bridge.run_turn(user_input, source="stdin") if bridge is not None else agent.run_turn(user_input, source="stdin")
            print(response)
            print()

    except KeyboardInterrupt:
        print("\n[agent] Ctrl+C — shutting down")

    ks.stop()
    return 0


def run_gui(cfg: Config, start_web: bool = False, start_display: bool = False, offline: bool = False, config_path: str = "config.yaml") -> int:
    """Run Mark 3 agent mode in the Tkinter desktop GUI (Phase 8+).

    Launches the shared AgentLoop through the Tkinter chat GUI
    (interfaces/gui_app.py). Close the window to quit.

    If start_web is True, also launches the FastAPI web server in a
    background thread so GUI and web interfaces share the same AgentLoop.

    If start_display is True, launches the second-monitor display window.

    If offline is True, disables agent-initiated internet access.
    """
    print("Aegis Mark 3 — GUI Mode")
    print("Starting Tkinter agent GUI. Close the window to quit.")
    print("-" * 60)

    logger = setup_runtime_logging()
    logger.info("GUI mode starting (web=%s, display=%s)", start_web, start_display)

    ks = get_kill_switch()
    ks.start()

    model_path = _resolve_path(cfg.get("llm.model_path"), config_path)
    if not model_path:
        _show_gui_error("ERROR: llm.model_path not set in config.yaml")
        return 1

    if not os.path.exists(str(model_path)):
        _show_gui_error(f"LLM model not found at: {model_path}\nThe GUI cannot start without the LLM model. Check config.yaml (llm.model_path).")
        return 1

    llm = LLMInterface(
        model_path=str(model_path),
        max_tokens=int(cfg.get("llm.max_tokens", 512)),
        temperature=float(cfg.get("llm.temperature", 0.7)),
    )
    print(f"[brain] loading model: {llm.model_name} ({llm.model_size_mb:.1f} MB)")
    try:
        llm.load()
    except Exception as exc:
        _show_gui_error(f"Failed to load LLM model '{model_path}': {exc}")
        return 1

    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory", "aegis.db")
    db = MemoryDB(db_path)

    config_dict = dict(cfg._data) if hasattr(cfg, "_data") else {}
    if offline:
        config_dict["internet"] = {"enabled": False}
    tools_setup(config_dict, memory_db=db)

    registry = ToolRegistry()
    register_all(registry)
    print(f"[tools] registered {len(registry.tool_names)} tools: {', '.join(registry.tool_names)}")

    event_bus = EventBus()
    agent = AgentLoop(cfg, llm, registry, event_bus, db)

    if start_web:
        web_cfg = cfg.get("web", {}) if isinstance(cfg, dict) else {}
        host = str(web_cfg.get("host", "127.0.0.1"))
        port = int(web_cfg.get("port", 8765))
        web_iface = WebInterface(agent, cfg)
        web_iface.start(host=host, port=port)

    if start_display:
        display = MonitorDisplay(cfg)
        display.set_status("Agent running — GUI active")
        display.add_log("Agent started (GUI)")
        display.start()
        print("[display] Second-monitor display started")

    from interfaces.gui_app import GuiAgentApp

    voice_cfg = config_dict.get("voice", {}) if isinstance(config_dict, dict) else {}
    voice = VoiceRuntime.from_config(config_dict, dim=64) if voice_cfg.get("enabled", False) else None

    tts_runtime = TTSRuntime.from_config(config_dict)

    stt = None
    stt_cfg = config_dict.get("stt", {}) if isinstance(config_dict, dict) else {}
    if isinstance(stt_cfg, dict) and stt_cfg.get("model_path"):
        from perception.stt import Stt

        stt_model = _resolve_path(str(stt_cfg["model_path"]), config_path)
        mic_cfg = config_dict.get("microphone", {}) if isinstance(config_dict, dict) else {}
        try:
            stt = Stt(
                event_bus,
                model_path=str(stt_model),
                sample_rate=int(mic_cfg.get("sample_rate", 16000)),
                device_index=mic_cfg.get("device_index") or None,
            )
        except Exception as exc:  # noqa: BLE001
            logging.warning("STT init skipped: %s", exc)

    app = GuiAgentApp(
        agent,
        voice=voice,
        config_path=config_path,
        tts_runtime=tts_runtime,
        stt=stt,
    )
    app.run()

    ks.stop()
    return 0


def run_web_only(cfg: Config, start_display: bool = False, offline: bool = False, config_path: str = "config.yaml") -> int:
    """Run only the web interface (no terminal chat)."""
    if offline:
        print("[offline] enforced — no agent internet access")
    print("Aegis Mark 3 — Web Interface Only")
    print("-" * 60)

    logger = setup_runtime_logging()
    logger.info("Web-only mode starting (display=%s)", start_display)

    # Start global kill-switch listener
    ks = get_kill_switch()
    ks.start()

    # Load LLM
    model_path = _resolve_path(cfg.get("llm.model_path"), config_path)
    if not model_path:
        print("ERROR: llm.model_path not set in config.yaml")
        return 1

    llm = LLMInterface(
        model_path=str(model_path),
        max_tokens=int(cfg.get("llm.max_tokens", 512)),
        temperature=float(cfg.get("llm.temperature", 0.7)),
    )
    print(f"[brain] loading model: {llm.model_name} ({llm.model_size_mb:.1f} MB)")
    llm.load()

    # Set up tools
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory", "aegis.db")
    db = MemoryDB(db_path)

    config_dict = dict(cfg._data) if hasattr(cfg, '_data') else {}
    if offline:
        config_dict["internet"] = {"enabled": False}
    tools_setup(config_dict, memory_db=db)

    registry = ToolRegistry()
    register_all(registry)
    print(f"[tools] registered {len(registry.tool_names)} tools: {', '.join(registry.tool_names)}")

    # Create shared agent loop
    event_bus = EventBus()
    agent = AgentLoop(cfg, llm, registry, event_bus, db)

    # Start monitor display if requested
    if start_display:
        display = MonitorDisplay(cfg)
        display.set_status("Agent running — web interface active")
        display.add_log("Agent started (web-only)")
        display.start()
        print("[display] Second-monitor display started")

    # Start web interface
    web_cfg = cfg.get("web", {}) if isinstance(cfg, dict) else {}
    host = str(web_cfg.get("host", "127.0.0.1"))
    port = int(web_cfg.get("port", 8765))
    web_iface = WebInterface(agent, cfg)
    web_iface.start(host=host, port=port)

    print("[web] Press Ctrl+C to stop\n")

    try:
        while True:
            import time
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[web] Ctrl+C — shutting down")

    ks.stop()
    return 0


def run_integration(cfg: Config, soak_seconds: float) -> int:
    """Run the full integration loop with graceful degradation and status display."""
    print("Aegis Phase 7 — Integration. Press q or Ctrl+C to stop.")

    logger = setup_runtime_logging()
    logger.info("Integration starting (soak_seconds=%s)", soak_seconds)

    event_bus = EventBus()
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory", "aegis.db")
    db = MemoryDB(db_path)

    mgr = IntegrationManager(cfg, event_bus, db)
    mgr.initialize()

    return mgr.run(duration_seconds=soak_seconds if soak_seconds > 0 else None)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logger = setup_runtime_logging()
    logger.info(
        "Aegis starting (offline=%s, scripted=%s, soak=%s, agent=%s, web=%s, web_only=%s, display=%s, kill_switch=%s)",
        args.offline,
        args.scripted,
        args.soak,
        args.agent,
        args.web,
        args.web_only,
        args.display,
        args.kill_switch,
    )

    try:
        cfg = Config.load(args.config)
    except FileNotFoundError as exc:
        logger.error("Configuration not found: %s", exc)
        return 1

    logger.info("Config loaded from %s", os.path.abspath(args.config))

    # Handle kill-switch CLI command (standalone)
    if args.kill_switch:
        ks = get_kill_switch()
        if args.kill_switch == "engage":
            ks.start()
            ks.engage()
            print("[kill switch] ENGAGED — all agent actions stopped")
            return 0
        elif args.kill_switch == "disengage":
            ks.disengage()
            print("[kill switch] Disengaged — agent actions resumed")
            return 0
        elif args.kill_switch == "status":
            print(f"[kill switch] {'ENGAGED' if ks.is_engaged() else 'ARMED'}")
            return 0

    if args.scripted:
        return run_scripted(cfg, args.offline, config_path=args.config)

    if args.web_only:
        return run_web_only(cfg, start_display=args.display, offline=args.offline, config_path=args.config)

    if args.agent:
        return run_agent(cfg, start_web=args.web, start_display=args.display, offline=args.offline, config_path=args.config)

    if args.gui:
        return run_gui(cfg, start_web=args.web, start_display=args.display, offline=args.offline, config_path=args.config)

    return run_integration(cfg, args.soak)


if __name__ == "__main__":
    sys.exit(main())
