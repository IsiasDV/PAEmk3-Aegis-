"""Global kill-switch for the Aegis agent.

Provides a system-wide hotkey that instantly stops all agent actions,
plus a CLI command and a programmatic flag. Uses pynput for global
keyboard listening on Windows/macOS/Linux.

Safety: the kill switch is checked before every tool call and at the
start of each agent loop iteration. When engaged, all tools return
an error and the agent loop halts.
"""

from __future__ import annotations

import threading
from typing import Callable, Optional

from core.logging_setup import get_logger

logger = get_logger()


class KillSwitch:
    """Global kill-switch with hotkey listener and programmatic control."""

    def __init__(self, hotkey: str = "ctrl+alt+k") -> None:
        self.hotkey = hotkey
        self._engaged = False
        self._lock = threading.Lock()
        self._listener: Optional[object] = None
        self._listener_thread: Optional[threading.Thread] = None
        self._callbacks: list[Callable[[], None]] = []
        self._started = False

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    def engage(self) -> None:
        """Engage the kill switch (stop all agent actions)."""
        with self._lock:
            if self._engaged:
                return
            self._engaged = True
        logger.warning("KILL SWITCH ENGAGED — all agent actions stopped")
        print("\n[KILL SWITCH] ENGAGED — all agent actions stopped")
        for cb in list(self._callbacks):
            try:
                cb()
            except Exception:  # noqa: BLE001
                pass

    def disengage(self) -> None:
        """Disengage the kill switch (allow agent actions to resume)."""
        with self._lock:
            self._engaged = False
        logger.info("Kill switch disengaged")
        print("[KILL SWITCH] Disengaged — agent actions resumed")

    def is_engaged(self) -> bool:
        """Return True if the kill switch is currently engaged."""
        with self._lock:
            return self._engaged

    def register_callback(self, cb: Callable[[], None]) -> None:
        """Register a callback to run when the kill switch is engaged."""
        self._callbacks.append(cb)

    # ------------------------------------------------------------------
    # Hotkey listener
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the global hotkey listener in a background thread."""
        if self._started:
            return
        try:
            from pynput import keyboard

            def on_activate() -> None:
                self.engage()

            # Parse the hotkey string into pynput key combinations
            combo = self._parse_hotkey(self.hotkey)
            self._listener = keyboard.GlobalHotKeys({combo: on_activate})
            self._listener_thread = threading.Thread(
                target=self._listener.run, daemon=True
            )
            self._listener_thread.start()
            self._started = True
            logger.info("Kill switch hotkey listener started: %s", self.hotkey)
            print(f"[kill switch] Global hotkey active: {self.hotkey}")
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to start kill switch listener: %s", exc)
            print(f"[kill switch] WARNING: could not start global hotkey: {exc}")

    def stop(self) -> None:
        """Stop the hotkey listener."""
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:  # noqa: BLE001
                pass
        self._started = False

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_hotkey(hotkey: str) -> str:
        """Convert a human-readable hotkey string to pynput format.

        Examples:
            "ctrl+alt+k" -> "<ctrl>+<alt>+k"
            "ctrl+shift+q" -> "<ctrl>+<shift>+q"
        """
        parts = hotkey.lower().split("+")
        mapped = []
        for part in parts:
            part = part.strip()
            if part in ("ctrl", "control"):
                mapped.append("<ctrl>")
            elif part in ("alt", "option"):
                mapped.append("<alt>")
            elif part in ("shift",):
                mapped.append("<shift>")
            elif part in ("cmd", "command", "win", "super"):
                mapped.append("<cmd>")
            else:
                mapped.append(part)
        return "+".join(mapped)


# Global singleton
_kill_switch: Optional[KillSwitch] = None


def get_kill_switch() -> KillSwitch:
    """Return the global kill-switch singleton."""
    global _kill_switch
    if _kill_switch is None:
        _kill_switch = KillSwitch()
    return _kill_switch


def engage_kill_switch() -> None:
    """Engage the global kill switch."""
    get_kill_switch().engage()


def disengage_kill_switch() -> None:
    """Disengage the global kill switch."""
    get_kill_switch().disengage()


def is_kill_switch_engaged() -> bool:
    """Return True if the kill switch is engaged."""
    return get_kill_switch().is_engaged()