"""Tkinter desktop GUI for the Aegis Mark 3 agent (Mark 3 GUI phase).

Runs the shared AgentLoop inside a background thread; the Tk mainloop
stays responsive and the chat UI updates via a thread-safe queue.

Usage:
    python -m interfaces.gui_app

This is the GUI surface for the Mark 3 agent — it reuses the same
AgentLoop / conversation memory as the terminal and web interfaces.
"""

from __future__ import annotations

import argparse
import os
import queue
import threading
from pathlib import Path

import tkinter as tk
import yaml
from tkinter import scrolledtext, ttk

from brain.agent_loop import AgentLoop
from brain.agent_voice_bridge import AgentVoiceBridge
from brain.llm_interface import LLMInterface
from brain.voice_runtime import VoiceRuntime
from core.config import Config
from core.event_bus import EventBus
from core.kill_switch import get_kill_switch
from core.logging_setup import setup_runtime_logging
from memory.db import MemoryDB
from tools.registry import ToolRegistry
from tools.safe_tools import register_all, setup as tools_setup


class GuiAgentApp:
    """Tkinter chat GUI that drives the shared AgentLoop."""

    DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"

    def __init__(
        self,
        agent: AgentLoop,
        voice: VoiceRuntime | None = None,
        config_path: str | None = None,
    ) -> None:
        self.agent = agent
        self.voice = voice
        self.bridge = AgentVoiceBridge(agent=agent, voice=voice) if voice is not None else None
        self.config_path: Path = Path(config_path) if config_path is not None else self.DEFAULT_CONFIG_PATH
        self.config_dict: dict = self._load_config_dict()
        self.root: tk.Tk | None = None
        self.chat_log: scrolledtext.ScrolledText | None = None
        self.entry: tk.Entry | None = None
        self.status: str = "idle"
        self._queue: "queue.Queue[dict]" = queue.Queue()
        self._worker: threading.Thread | None = None
        self._last_input: str = ""
        self._settings_window: tk.Toplevel | None = None

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str) -> None:
        if self.chat_log is None:
            return
        self.chat_log.insert("end", msg + "\n")
        self.chat_log.see("end")

    def _poll(self) -> None:
        """Tkinter mainloop callback: drain the agent-response queue."""
        try:
            while True:
                item = self._queue.get_nowait()
                if item.get("kind") == "response":
                    self._log(f"Aegis: {item.get('text', '')}")
                elif item.get("kind") == "status":
                    item_payload = item.get("payload")
                    if isinstance(item_payload, dict):
                        speakers = item_payload.get("voice", {}).get("speakers", []) or []
                        self.status = f"voice:{list(speakers)}"
                    else:
                        self.status = str(item.get("status", "idle"))
        except queue.Empty:
            pass
        if self.root is not None:
            self.root.after(100, self._poll)

    # ------------------------------------------------------------------
    # Agent driving
    # ------------------------------------------------------------------

    def send(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        if self._worker is not None and self._worker.is_alive():
            return
        self._last_input = text
        self._log(f"User: {text}")
        if self.entry is not None:
            self.entry.delete(0, "end")
        self._worker = threading.Thread(target=self._run_turn, daemon=True)
        self._worker.start()

    def _run_turn(self) -> None:
        response = self.bridge.run_turn(self._last_input, source="gui") if self.bridge is not None else self.agent.run_turn(self._last_input, source="gui")
        status_payload = self.agent.status()
        if self.bridge is not None:
            status_payload = self.bridge.status()
        self._queue.put({"kind": "response", "text": response})
        self._queue.put({"kind": "status", "status": "idle", "payload": status_payload})

    # ------------------------------------------------------------------
    # Settings menu (edit config.yaml-backed values in-app)
    # ------------------------------------------------------------------

    def _load_config_dict(self) -> dict:
        """Load the YAML config into a plain dict (for in-app editing)."""
        try:
            with open(self.config_path, "r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    def _save_config_dict(self, data: dict) -> None:
        """Write a plain dict back to the YAML config file."""
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.config_path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(data, fh, default_flow_style=False)
        self.config_dict = data

    def open_settings(self) -> None:
        """Open the in-app settings window for editing config-backed values."""
        if self._settings_window is not None and self._settings_window.winfo_exists():
            self._settings_window.lift()
            return
        win = tk.Toplevel(self.root)
        self._settings_window = win
        win.title("Aegis — Settings")
        win.geometry("540x380")

        voice_cfg = self.config_dict.get("voice") or {}
        if not isinstance(voice_cfg, dict):
            voice_cfg = {}
        var_enabled = tk.BooleanVar(value=bool(voice_cfg.get("enabled", False)))
        var_stt_engine = tk.StringVar(value=str(voice_cfg.get("stt_engine") or "vosk"))
        var_tts_engine = tk.StringVar(value=str(voice_cfg.get("tts_engine") or "piper"))
        var_record = tk.BooleanVar(value=bool(voice_cfg.get("record_conversations", False)))
        var_recordings_path = tk.StringVar(value=str(voice_cfg.get("recordings_path") or "logs/voice_conversations.jsonl"))

        frm = ttk.Frame(win, padding=12)
        frm.pack(fill="both", expand=True)

        ttk.Label(frm, text="Voice").pack(anchor="w")
        ttk.Checkbutton(frm, text="Enable voice subsystem", variable=var_enabled).pack(anchor="w")
        ttk.Label(frm, text="STT engine").pack(anchor="w")
        ttk.Entry(frm, textvariable=var_stt_engine, width=40).pack(fill="x", anchor="w")
        ttk.Label(frm, text="TTS engine").pack(anchor="w")
        ttk.Entry(frm, textvariable=var_tts_engine, width=40).pack(fill="x", anchor="w")
        ttk.Checkbutton(frm, text="Record conversations for training", variable=var_record).pack(anchor="w")
        ttk.Label(frm, text="Recordings JSONL path").pack(anchor="w")
        ttk.Entry(frm, textvariable=var_recordings_path, width=40).pack(fill="x", anchor="w")

        btns = ttk.Frame(frm)
        btns.pack(fill="x", pady=(12, 0))

        def _save_and_close() -> None:
            voice_cfg["enabled"] = bool(var_enabled.get())
            voice_cfg["stt_engine"] = var_stt_engine.get().strip() or "vosk"
            voice_cfg["tts_engine"] = var_tts_engine.get().strip() or "piper"
            voice_cfg["record_conversations"] = bool(var_record.get())
            voice_cfg["recordings_path"] = var_recordings_path.get().strip() or "logs/voice_conversations.jsonl"
            new_cfg = dict(self.config_dict)
            new_cfg["voice"] = voice_cfg
            self._save_config_dict(new_cfg)
            if bool(voice_cfg.get("enabled", False)) != bool(self.voice is not None):
                voice = VoiceRuntime.from_config(self.config_dict, dim=64) if self.config_dict.get("voice", {}).get("enabled", False) else None
                self.voice = voice
                self.bridge = AgentVoiceBridge(agent=self.agent, voice=voice) if voice is not None else None
                self.agent.bridge = self.bridge
            win.destroy()

        def _cancel() -> None:
            win.destroy()

        ttk.Button(btns, text="Save", command=_save_and_close).pack(side="right")
        ttk.Button(btns, text="Cancel", command=_cancel).pack(side="right", padx=(0, 8))

    # ------------------------------------------------------------------
    # Window
    # ------------------------------------------------------------------

    def run(self) -> None:
        self.root = tk.Tk()
        self.root.title("Aegis Mark 3 — Agent GUI")
        self.chat_log = scrolledtext.ScrolledText(self.root, wrap=tk.WORD, height=20, width=80)
        self.chat_log.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=10)
        bottom = ttk.Frame(self.root)
        bottom.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=10)
        self.entry = tk.Entry(bottom, width=80)
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        send_btn = ttk.Button(bottom, text="Send", command=self._on_send)
        send_btn.pack(side=tk.RIGHT, padx=(8, 0))
        status_lbl = ttk.Label(self.root, text=f"Status: {self.status}", anchor="w")
        status_lbl.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 10))
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._poll)
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        file_menu = tk.Menu(self.root, tearoff=0)
        file_menu.add_command(label="Settings...", command=self.open_settings)
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=self._on_close)
        menubar.add_cascade(label="File", menu=file_menu)
        self.root.mainloop()

    def _on_send(self) -> None:
        if self.entry is None:
            return
        text = self.entry.get()
        self.entry.delete(0, "end")
        self.send(text)

    def _on_close(self) -> None:
        if self.root is not None:
            self.root.destroy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aegis Mark 3 — Tkinter agent GUI")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(argv)

    logging = setup_runtime_logging()
    logging.info("GUI mode starting (config=%s)", args.config)

    cfg = Config.load(args.config)
    model_path = cfg.get("llm.model_path")
    if not model_path:
        print("ERROR: llm.model_path not set in config.yaml")
        return 1

    llm = LLMInterface(
        model_path=str(model_path),
        max_tokens=int(cfg.get("llm.max_tokens", 512)),
        temperature=float(cfg.get("llm.temperature", 0.7)),
    )
    llm.load()

    db = MemoryDB(str(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "memory", "aegis.db")))
    config_dict = dict(cfg._data) if hasattr(cfg, "_data") else {}
    tools_setup(config_dict, memory_db=db)
    registry = ToolRegistry()
    register_all(registry)

    event_bus = EventBus()
    agent = AgentLoop(cfg, llm, registry, event_bus, db)

    voice_cfg = config_dict.get("voice", {}) if isinstance(config_dict, dict) else {}
    voice = VoiceRuntime.from_config(config_dict, dim=64) if voice_cfg.get("enabled", False) else None
    app = GuiAgentApp(agent, voice=voice, config_path=args.config)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
