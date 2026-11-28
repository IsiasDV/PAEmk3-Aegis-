"""Text-to-speech runtime for the Aegis Mark 3 agent.

Uses ``pyttsx3`` (Windows built-in SAPI voices) so the app can speak
without downloading external voice models. Designed to be safe to call
from a background thread: ``speak()`` is blocking, so callers should run
it in their own worker thread.

Config (config.yaml):
    tts:
      enabled: true
      engine: pyttsx3
      voice: null          # optional system voice id/name
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import pyttsx3  # type: ignore

    _PYTTSX3_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _PYTTSX3_AVAILABLE = False


class TTSRuntime:
    """Speak text through a local text-to-speech engine."""

    def __init__(
        self,
        enabled: bool = False,
        engine: str = "pyttsx3",
        voice: str | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.engine = (engine or "pyttsx3").lower()
        self.voice = voice
        self._engine: object | None = None
        if self.enabled:
            self._init_engine()

    @classmethod
    def from_config(cls, cfg: dict) -> "TTSRuntime":
        """Build a TTS runtime from a plain config dict."""
        tts_cfg = cfg.get("tts", {}) if isinstance(cfg, dict) else {}
        if not isinstance(tts_cfg, dict):
            tts_cfg = {}
        return cls(
            enabled=bool(tts_cfg.get("enabled", False)),
            engine=str(tts_cfg.get("engine") or "pyttsx3"),
            voice=tts_cfg.get("voice"),
        )

    def _init_engine(self) -> None:
        """Initialise the underlying speech engine once."""
        if self._engine is not None:
            return
        if self.engine != "pyttsx3":
            logger.warning("TTS engine '%s' not supported; falling back to pyttsx3", self.engine)
            self.engine = "pyttsx3"
        if not _PYTTSX3_AVAILABLE:
            logger.warning("pyttsx3 is not installed; TTS disabled")
            self.enabled = False
            return
        try:
            engine = pyttsx3.init()
            if self.voice:
                try:
                    engine.setProperty("voice", self.voice)
                except Exception:
                    logger.warning("TTS voice %r could not be set", self.voice)
            self._engine = engine
            logger.info("TTS engine ready (voice=%s)", self.voice or "default")
        except Exception as exc:  # noqa: BLE001
            logger.warning("TTS init failed: %s", exc)
            self._engine = None
            self.enabled = False

    def speak(self, text: str) -> None:
        """Speak *text* (blocking). No-op when disabled or text is empty."""
        text = (text or "").strip()
        if not self.enabled or not text:
            return
        if self._engine is None:
            self._init_engine()
        if self._engine is None:
            return
        try:
            self._engine.say(text)  # type: ignore[attr-defined]
            self._engine.runAndWait()  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001
            logger.warning("TTS speak failed: %s", exc)

    def status(self) -> dict:
        """Return a small status dict for the UI/agent status line."""
        return {
            "enabled": self.enabled,
            "engine": self.engine,
            "ready": self._engine is not None,
        }
