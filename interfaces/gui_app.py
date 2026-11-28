"""Tkinter desktop GUI for the Aegis Mark 3 agent.

Features:
 - Procedural robot face (Canvas, no image assets required)
 - Live camera feed (OpenCV) with on/off toggle
 - Read-only chat log (user types only in the input field)
 - Enter to send, Send button, error-safe bot replies
 - Voice enable toggle from Settings

Usage:
    python -m interfaces.gui_app
"""
from __future__ import annotations

import argparse
import os
import queue
import threading
from pathlib import Path

import tkinter as tk
import yaml
from tkinter import scrolledtext, ttk, messagebox

from brain.agent_loop import AgentLoop
from brain.agent_voice_bridge import AgentVoiceBridge
from brain.llm_interface import LLMInterface
from brain.tts import TTSRuntime
from brain.voice_runtime import VoiceRuntime
from core.config import Config

# Optional microphone + STT (degraded gracefully if unavailable)
try:
    from perception.stt import Stt

    _STT_AVAILABLE = True
except Exception:  # pragma: no cover - optional deps
    _STT_AVAILABLE = False
from core.event_bus import EventBus
from core.kill_switch import get_kill_switch
from core.logging_setup import setup_runtime_logging
from memory.db import MemoryDB
from tools.registry import ToolRegistry
from tools.safe_tools import register_all, setup as tools_setup

# Optional camera + PIL imports (degraded gracefully if unavailable)
try:
    import cv2
    from PIL import Image, ImageTk
    _CAMERA_AVAILABLE = True
except Exception:  # pragma: no cover - optional deps
    _CAMERA_AVAILABLE = False


class GuiAgentApp:
    """Tkinter chat GUI that drives the shared AgentLoop."""

    DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"

    def __init__(
        self,
        agent: AgentLoop,
        voice: VoiceRuntime | None = None,
        config_path: str | None = None,
        tts_runtime: TTSRuntime | None = None,
        stt: Stt | None = None,
    ) -> None:
        self.agent = agent
        self.voice = voice
        self.bridge = AgentVoiceBridge(agent=agent, voice=voice) if voice is not None else None
        self.tts = tts_runtime
        self.stt = stt
        self.config_path: Path = Path(config_path) if config_path is not None else self.DEFAULT_CONFIG_PATH
        self.config_dict: dict = self._load_config_dict()
        self.root: tk.Tk | None = None

        # Layout panels
        self.face_canvas: tk.Canvas | None = None
        self.camera_label: tk.Label | None = None
        self.camera_btn: ttk.Button | None = None
        self.chat_log: scrolledtext.ScrolledText | None = None
        self.entry: tk.Entry | None = None
        self.status_lbl: ttk.Label | None = None

        # State
        self.status: str = "idle"
        self._queue: "queue.Queue[dict]" = queue.Queue()
        self._worker: threading.Thread | None = None
        self._last_input: str = ""
        self._settings_window: tk.Toplevel | None = None
        self._camera: object | None = None
        self._camera_running = False
        self._camera_job: str | None = None  # Tk after id
        self._listen_btn: ttk.Button | None = None
        self._listening = False
        self._tts_thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Robot face (procedural, no image assets)
    # ------------------------------------------------------------------

    def _draw_robot_face(self) -> None:
        """Draw a friendly robot face on the face canvas."""
        if self.face_canvas is None:
            return
        c = self.face_canvas
        c.delete("all")
        w = int(c.winfo_width() or 200)
        h = int(c.winfo_height() or 200)
        cx, cy = w // 2, h // 2

        # Head
        c.create_oval(20, 20, w - 20, h - 20, fill="#2d2d2d", outline="#555555", width=3, tags="face")
        # Visor / eyes area
        c.create_rectangle(cx - 70, cy - 40, cx + 70, cy + 40, fill="#1a1a1a", outline="#444444", width=2, tags="face")
        # Eyes
        c.create_oval(cx - 45, cy - 20, cx - 15, cy + 20, fill="#00ff88", outline="", tags="face")
        c.create_oval(cx + 15, cy - 20, cx + 45, cy + 20, fill="#00ff88", outline="", tags="face")
        # Eye glints
        c.create_oval(cx - 36, cy - 12, cx - 28, cy - 4, fill="white", outline="", tags="face")
        c.create_oval(cx + 28, cy - 12, cx + 36, cy - 4, fill="white", outline="", tags="face")
        # Mouth / speaker grill
        c.create_rectangle(cx - 30, cy + 60, cx + 30, cy + 85, fill="#1a1a1a", outline="#555555", width=1, tags="face")
        for i in range(-2, 3):
            c.create_line(cx + i * 12, cy + 60, cx + i * 12, cy + 85, fill="#444444", width=2, tags="face")
        # Antennae
        c.create_line(cx - 25, 20, cx - 45, 0, fill="#555555", width=3, tags="face")
        c.create_line(cx + 25, 20, cx + 45, 0, fill="#555555", width=3, tags="face")
        c.create_oval(cx - 48, -4, cx - 42, 2, fill="#00ff88", outline="", tags="face")
        c.create_oval(cx + 42, -4, cx + 48, 2, fill="#00ff88", outline="", tags="face")
        # Status light (glowing when listening/thinking)
        c.create_oval(cx, cy - 55, cx + 8, cy - 47, fill="#333333", outline="", tags="status_light")

    def _set_listening(self, active: bool) -> None:
        """Pulse the status light when the bot is listening/thinking."""
        if self.face_canvas is None:
            return
        color = "#00ff88" if active else "#333333"
        self.face_canvas.itemconfigure("status_light", fill=color)

    # ------------------------------------------------------------------
    # Camera
    # ------------------------------------------------------------------

    def _toggle_camera(self) -> None:
        """Start or stop the live camera feed."""
        if not _CAMERA_AVAILABLE:
            messagebox.showinfo(
                "Camera unavailable",
                "OpenCV/PIL are not installed in this build, so the camera cannot be shown.",
            )
            return
        if self._camera_running:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self) -> None:
        if self._camera_running or self.camera_label is None:
            return
        try:
            cam_idx = int((self.config_dict.get("camera") or {}).get("index", 0))
        except Exception:
            cam_idx = 0
        try:
            cap = cv2.VideoCapture(cam_idx)
        except Exception as exc:
            messagebox.showerror("Camera error", f"Could not open camera: {exc}")
            return
        if not cap.isOpened():
            cap.release()
            messagebox.showerror("Camera error", f"Could not open camera device {cam_idx}.")
            return
        self._camera = cap
        self._camera_running = True
        if self.camera_btn is not None:
            self.camera_btn.configure(text="Camera: OFF")
        self._camera_frame()

    def _stop_camera(self) -> None:
        self._camera_running = False
        if self._camera_job is not None and self.root is not None:
            try:
                self.root.after_cancel(self._camera_job)
            except Exception:
                pass
            self._camera_job = None
        if self._camera is not None:
            try:
                self._camera.release()
            except Exception:
                pass
            self._camera = None
        if self.camera_btn is not None:
            self.camera_btn.configure(text="Camera: ON")
        if self.camera_label is not None:
            self.camera_label.configure(image="")
            self.camera_label.image = None

    def _camera_frame(self) -> None:
        """Grab one frame, show it, and reschedule."""
        if not self._camera_running or self._camera is None or self.camera_label is None or self.root is None:
            return
        try:
            ret, frame = self._camera.read()
        except Exception:
            ret = False
        if ret and frame is not None:
            try:
                frame = cv2.resize(frame, (320, 240))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame)
                imgtk = ImageTk.PhotoImage(image=img)
                self.camera_label.configure(image=imgtk)
                self.camera_label.image = imgtk  # keep a reference
            except Exception:
                pass
        self._camera_job = self.root.after(60, self._camera_frame)

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str) -> None:
        if self.chat_log is None:
            return
        self.chat_log.configure(state="normal")
        self.chat_log.insert("end", msg + "\n")
        self.chat_log.configure(state="disabled")
        self.chat_log.see("end")

    def _poll(self) -> None:
        """Tkinter mainloop callback: drain the agent-response queue."""
        try:
            while True:
                item = self._queue.get_nowait()
                if item.get("kind") == "response":
                    response_text = item.get("text", "")
                    self._log(f"Aegis: {response_text}")
                    self._set_listening(False)
                    self._speak_response(response_text)
                elif item.get("kind") == "error":
                    self._log(f"Error: {item.get('text', '')}")
                    self._set_listening(False)
                elif item.get("kind") == "status":
                    item_payload = item.get("payload")
                    if isinstance(item_payload, dict):
                        speakers = item_payload.get("voice", {}).get("speakers", []) or []
                        self.status = f"voice:{list(speakers)}"
                    else:
                        self.status = str(item.get("status", "idle"))
                    if self.status_lbl is not None:
                        self.status_lbl.configure(text=f"Status: {self.status}")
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
        self._set_listening(True)
        if self.entry is not None:
            self.entry.delete(0, "end")
        self._worker = threading.Thread(target=self._run_turn, daemon=True)
        self._worker.start()

    def _run_turn(self) -> None:
        try:
            response = (
                self.bridge.run_turn(self._last_input, source="gui")
                if self.bridge is not None
                else self.agent.run_turn(self._last_input, source="gui")
            )
            self._queue.put({"kind": "response", "text": response})
        except Exception as exc:  # noqa: BLE001 - surface errors safely in the GUI
            self._queue.put({"kind": "error", "text": f"Bot reply failed: {exc}"})
        finally:
            status_payload = self.agent.status()
            if self.bridge is not None:
                status_payload = self.bridge.status()
            self._queue.put({"kind": "status", "status": "idle", "payload": status_payload})

    # ------------------------------------------------------------------
    # Voice input (microphone -> STT -> agent) and speech output (TTS)
    # ------------------------------------------------------------------

    def _start_listening(self) -> None:
        """Start live microphone transcription (vosk) in the background."""
        if self._listening:
            return
        if not _STT_AVAILABLE:
            messagebox.showinfo(
                "Microphone unavailable",
                "vosk/sounddevice are not installed in this build, so microphone input is unavailable.",
            )
            return
        if self.stt is None:
            messagebox.showinfo(
                "STT not configured",
                "Set stt.model_path in config.yaml and restart Aegis to enable microphone input.",
            )
            return
        try:
            self.stt.register_transcription_callback(self._on_stt_transcription)
            self.stt.start()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Microphone error", f"Could not start microphone: {exc}")
            return
        self._listening = True
        if self._listen_btn is not None:
            self._listen_btn.configure(text="Listening... (click to stop)")
        self._log("[microphone] listening started — speak to talk to Aegis")

    def _stop_listening(self) -> None:
        if not self._listening:
            return
        if self.stt is not None:
            try:
                self.stt.stop()
            except Exception:  # noqa: BLE001
                pass
        self._listening = False
        if self._listen_btn is not None:
            self._listen_btn.configure(text="Listen")
        self._log("[microphone] listening stopped")

    def _toggle_listening(self) -> None:
        if self._listening:
            self._stop_listening()
        else:
            self._start_listening()

    def _on_stt_transcription(self, text: str) -> None:
        """Called from the STT background thread; marshal into the Tk loop."""
        if not text:
            return
        if self.root is not None:
            self.root.after(0, lambda t=text: self._dispatch_stt_text(t))

    def _dispatch_stt_text(self, text: str) -> None:
        """Feed a speech transcription into the agent like typed text."""
        if self._worker is not None and self._worker.is_alive():
            self._log(f"User (voice): {text} [not processed — Aegis is busy]")
            return
        self.send(text)

    def _speak_response(self, text: str) -> None:
        """Speak the agent's response in a daemon thread (keeps GUI responsive)."""
        if self.tts is None or not self.tts.enabled or not (text or "").strip():
            return
        def _worker() -> None:
            try:
                self.tts.speak(text)
            except Exception:  # noqa: BLE001
                pass
        self._tts_thread = threading.Thread(target=_worker, daemon=True)
        self._tts_thread.start()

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
        self.root.minsize(700, 520)

        # Menu bar
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        file_menu = tk.Menu(self.root, tearoff=0)
        file_menu.add_command(label="Settings...", command=self.open_settings)
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=self._on_close)
        menubar.add_cascade(label="File", menu=file_menu)

        cam_menu = tk.Menu(self.root, tearoff=0)
        cam_menu.add_command(
            label="Camera: ON" if _CAMERA_AVAILABLE else "Camera (unavailable)",
            command=self._toggle_camera,
        )
        menubar.add_cascade(label="Camera", menu=cam_menu)

        # Top row: robot face (left) + camera (right)
        top = ttk.Frame(self.root)
        top.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(8, 4))

        face_panel = ttk.Labelframe(top, text="Aegis", padding=10)
        face_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        self.face_canvas = tk.Canvas(face_panel, width=200, height=200, bg="#1a1a1a", highlightthickness=0)
        self.face_canvas.pack()
        self.face_canvas.bind("<Configure>", lambda _e: self._draw_robot_face())

        cam_panel = ttk.Labelframe(top, text="Camera", padding=6)
        cam_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        if _CAMERA_AVAILABLE:
            self.camera_label = tk.Label(cam_panel, bg="#000000", width=320, height=240)
            self.camera_label.pack()
            self.camera_btn = ttk.Button(cam_panel, text="Camera: ON", command=self._toggle_camera)
            self.camera_btn.pack(pady=(4, 0))
        else:
            ttk.Label(cam_panel, text="Camera unavailable (OpenCV/PIL not installed)").pack(padx=10, pady=10)

        # Chat log (middle, read-only)
        log_frame = ttk.Frame(self.root)
        log_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(8, 0))
        self.chat_log = scrolledtext.ScrolledText(log_frame, wrap=tk.WORD, height=18, width=90)
        self.chat_log.configure(state="disabled")
        self.chat_log.pack(fill=tk.BOTH, expand=True)

        # Bottom: input + send + listen
        bottom = ttk.Frame(self.root)
        bottom.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(8, 10))
        self.entry = tk.Entry(bottom, width=90)
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.entry.bind("<Return>", lambda _e: self._on_send())
        self._listen_btn = ttk.Button(bottom, text="Listen", command=self._toggle_listening)
        self._listen_btn.pack(side=tk.RIGHT, padx=(8, 0))
        send_btn = ttk.Button(bottom, text="Send", command=self._on_send)
        send_btn.pack(side=tk.RIGHT, padx=(8, 0))

        # Status bar
        self.status_lbl = ttk.Label(self.root, text=f"Status: {self.status}", anchor="w")
        self.status_lbl.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 10))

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
        self._stop_camera()
        self._stop_listening()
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

    tts_runtime = TTSRuntime.from_config(config_dict)

    stt = None
    stt_cfg = config_dict.get("stt", {}) if isinstance(config_dict, dict) else {}
    if _STT_AVAILABLE and isinstance(stt_cfg, dict) and stt_cfg.get("model_path"):
        model_path = str(stt_cfg["model_path"])
        if not os.path.isabs(model_path):
            model_path = os.path.abspath(
                os.path.join(os.path.dirname(os.path.abspath(args.config)), model_path)
            )
        mic_cfg = config_dict.get("microphone", {}) if isinstance(config_dict, dict) else {}
        try:
            stt = Stt(
                event_bus,
                model_path=model_path,
                sample_rate=int(mic_cfg.get("sample_rate", 16000)),
                device_index=mic_cfg.get("device_index"),
            )
        except Exception as exc:  # noqa: BLE001
            logging.warning("STT init skipped: %s", exc)

    app = GuiAgentApp(
        agent,
        voice=voice,
        config_path=args.config,
        tts_runtime=tts_runtime,
        stt=stt,
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
