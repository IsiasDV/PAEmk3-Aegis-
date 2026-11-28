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

import tkinter as tk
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

    def __init__(self, agent: AgentLoop, voice: VoiceRuntime | None = None) -> None:
        self.agent = agent
        self.voice = voice
        self.bridge = AgentVoiceBridge(agent=agent, voice=voice) if voice is not None else None
        self.root: tk.Tk | None = None
        self.chat_log: scrolledtext.ScrolledText | None = None
        self.entry: tk.Entry | None = None
        self.status: str = "idle"
        self._queue: "queue.Queue[dict]" = queue.Queue()
        self._worker: threading.Thread | None = None
        self._last_input: str = ""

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
    app = GuiAgentApp(agent, voice=voice)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
