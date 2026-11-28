"""Second-monitor display window for the Aegis agent.

Creates a fullscreen tkinter window on the agent's designated monitor
(configured in config.yaml, default: second monitor). Shows agent
status, thoughts, recent logs, and output. Updates in real-time.

If only one monitor exists, falls back to a labeled window on that
monitor and logs the fallback.
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import ttk
from typing import Any, Optional, Callable

from core.config import Config
from core.logging_setup import get_logger
from core.kill_switch import get_kill_switch

logger = get_logger()


class MonitorDisplay:
    """Fullscreen display window on the agent's monitor."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.root: Optional[tk.Tk] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._status_text = "Initializing..."
        self._thoughts_text = "No thoughts yet."
        self._logs_text = ""
        self._output_text = ""
        self._update_callback: Optional[Callable[[], None]] = None
        self._kill_switch = get_kill_switch()

        # Detect monitors
        from screeninfo import get_monitors
        self._monitors = get_monitors()
        self._agent_monitor_index = int(
            cfg.get("monitor.agent_monitor_index", 1)
        )
        self._input_clamped = bool(cfg.get("monitor.input_clamped", True))

    @property
    def monitors(self) -> list:
        return self._monitors

    def agent_monitor(self) -> Any:
        """Return the screeninfo Monitor object for the agent's monitor."""
        if not self._monitors:
            raise RuntimeError("No monitors detected")
        idx = min(self._agent_monitor_index, len(self._monitors) - 1)
        return self._monitors[idx]

    def has_second_monitor(self) -> bool:
        return len(self._monitors) > 1

    def start(self) -> None:
        """Start the display window in a background thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        logger.info("Monitor display started on monitor index %s", self._agent_monitor_index)

    def stop(self) -> None:
        """Stop the display window."""
        self._running = False
        if self.root is not None:
            try:
                self.root.after(0, self.root.destroy)
            except Exception:  # noqa: BLE001
                pass

    def set_status(self, text: str) -> None:
        self._status_text = text

    def set_thoughts(self, text: str) -> None:
        self._thoughts_text = text

    def add_log(self, text: str) -> None:
        self._logs_text = f"{text}\n{self._logs_text}"
        lines = self._logs_text.split("\n")
        if len(lines) > 100:
            self._logs_text = "\n".join(lines[:100])

    def set_output(self, text: str) -> None:
        self._output_text = text

    def set_update_callback(self, cb: Callable[[], None]) -> None:
        """Register a callback to poll for updates from the agent."""
        self._update_callback = cb

    def _run(self) -> None:
        """Run the tkinter main loop (blocking, called in background thread)."""
        try:
            self._build_ui()
        except Exception as exc:  # noqa: BLE001
            logger.error("Monitor display failed: %s", exc)
            print(f"[display] ERROR: {exc}")
            print("[display] Falling back to console-only mode")

    def _build_ui(self) -> None:
        self.root = tk.Tk()
        self.root.title("Aegis Agent — Monitor Display")

        mon = self.agent_monitor()
        is_fallback = not self.has_second_monitor() and self._agent_monitor_index >= len(self._monitors)

        if is_fallback:
            self.root.geometry(f"{mon.width}x{mon.height}+{mon.x}+{mon.y}")
            self.root.attributes("-topmost", True)
            label_suffix = f" (FALLBACK — only {len(self._monitors)} monitor(s) detected)"
            logger.warning(
                "Only %d monitor(s) detected; using fallback window on monitor 0",
                len(self._monitors),
            )
        else:
            self.root.geometry(f"{mon.width}x{mon.height}+{mon.x}+{mon.y}")
            self.root.attributes("-fullscreen", True)
            label_suffix = f" — Agent Monitor {self._agent_monitor_index}"

        self.root.configure(bg="#0f172a")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        title = tk.Label(
            self.root,
            text=f"Aegis Agent{label_suffix}",
            font=("Segoe UI", 16, "bold"),
            bg="#1e293b",
            fg="#38bdf8",
            pady=10,
        )
        title.pack(fill=tk.X)

        self.status_var = tk.StringVar(value=self._status_text)
        status_label = tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Segoe UI", 11),
            bg="#1e293b",
            fg="#e2e8f0",
            pady=5,
        )
        status_label.pack(fill=tk.X)

        self.ks_var = tk.StringVar(value="Kill switch: ARMED")
        ks_label = tk.Label(
            self.root,
            textvariable=self.ks_var,
            font=("Segoe UI", 10),
            bg="#1e293b",
            fg="#22c55e",
            pady=3,
        )
        ks_label.pack(fill=tk.X)
        self._ks_label = ks_label

        paned = ttk.PanedWindow(self.root, orient=tk.VERTICAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        thoughts_frame = tk.Frame(paned, bg="#1e293b")
        tk.Label(
            thoughts_frame, text="THOUGHTS",
            font=("Segoe UI", 10, "bold"), bg="#1e293b", fg="#38bdf8"
        ).pack(anchor=tk.W, padx=5, pady=2)
        self.thoughts_text = tk.Text(
            thoughts_frame, height=6, bg="#0f172a", fg="#e2e8f0",
            font=("Consolas", 10), wrap=tk.WORD, state=tk.DISABLED
        )
        self.thoughts_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        paned.add(thoughts_frame)

        logs_frame = tk.Frame(paned, bg="#1e293b")
        tk.Label(
            logs_frame, text="LOGS",
            font=("Segoe UI", 10, "bold"), bg="#1e293b", fg="#38bdf8"
        ).pack(anchor=tk.W, padx=5, pady=2)
        self.logs_text = tk.Text(
            logs_frame, height=8, bg="#0f172a", fg="#94a3b8",
            font=("Consolas", 9), wrap=tk.WORD, state=tk.DISABLED
        )
        self.logs_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        paned.add(logs_frame)

        output_frame = tk.Frame(paned, bg="#1e293b")
        tk.Label(
            output_frame, text="OUTPUT",
            font=("Segoe UI", 10, "bold"), bg="#1e293b", fg="#38bdf8"
        ).pack(anchor=tk.W, padx=5, pady=2)
        self.output_text = tk.Text(
            output_frame, height=8, bg="#0f172a", fg="#22c55e",
            font=("Consolas", 10), wrap=tk.WORD, state=tk.DISABLED
        )
        self.output_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        paned.add(output_frame)

        hint = tk.Label(
            self.root,
            text="Press ESC to exit fullscreen | Global kill-switch: Ctrl+Alt+K",
            font=("Segoe UI", 9),
            bg="#0f172a",
            fg="#64748b",
            pady=5,
        )
        hint.pack(fill=tk.X)

        self.root.bind("<Escape>", lambda e: self.root.attributes("-fullscreen", False))

        self._poll_updates()
        self.root.mainloop()

    def _poll_updates(self) -> None:
        if not self._running or self.root is None:
            return

        if self._kill_switch.is_engaged():
            self.ks_var.set("Kill switch: ENGAGED (stop all actions)")
            self._ks_label.configure(fg="#ef4444")
        else:
            self.ks_var.set("Kill switch: ARMED")
            self._ks_label.configure(fg="#22c55e")

        self.status_var.set(self._status_text)
        self._set_text_widget(self.thoughts_text, self._thoughts_text)
        self._set_text_widget(self.logs_text, self._logs_text)
        self._set_text_widget(self.output_text, self._output_text)

        if self._update_callback is not None:
            try:
                self._update_callback()
            except Exception:  # noqa: BLE001
                pass

        self.root.after(1000, self._poll_updates)

    def _set_text_widget(self, widget: tk.Text, text: str) -> None:
        widget.configure(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, text)
        widget.configure(state=tk.DISABLED)
        widget.see(tk.END)

    def _on_close(self) -> None:
        self._running = False
        if self.root is not None:
            self.root.quit()