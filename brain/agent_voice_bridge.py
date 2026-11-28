"""Agent-voice bridge: connects the AgentLoop with the composed VoiceRuntime."""

from __future__ import annotations

from typing import Any

from brain.voice_runtime import VoiceRuntime


class AgentVoiceBridge:
    """Bridges an AgentLoop with a VoiceRuntime for voice-aware status/turns."""

    def __init__(self, agent: Any, voice: VoiceRuntime) -> None:
        self.agent = agent
        self.voice = voice

    def status(self) -> dict[str, Any]:
        """Return agent status merged with voice subsystem status."""
        merged = dict(self.agent.status())
        merged["voice"] = self.voice.status()
        return merged

    def enroll(self, speaker_id: str, audio: bytes) -> str:
        """Enroll a speaker through the voice runtime."""
        return self.voice.enroll(speaker_id=speaker_id, audio=audio)

    def identify(self, audio: bytes) -> str | None:
        """Identify the speaker in *audio* through the voice runtime."""
        return self.voice.identify(audio=audio)

    def run_turn(self, user_input: str, source: str = "user") -> str:
        """Run one agent turn through the loop and record the voice conversation."""
        response = self.agent.run_turn(user_input, source=source)
        self.record_conversation(user_text=user_input, response=response, source=source)
        return response

    def record_conversation(
        self,
        user_text: str,
        response: str,
        source: str = "voice",
    ) -> dict[str, Any] | None:
        """Record a completed voice conversation turn (user input + agent response)."""
        return self.voice.record_conversation(
            speaker_id=None,
            user_text=user_text,
            response_text=response,
            source=source,
        )

    def train_from_directory(
        self,
        audio_dir,
        speaker_map: dict[str, str] | None = None,
        epochs: int = 1,
        lr: float = 0.01,
    ):
        """Train the voice runtime from an audio directory."""
        return self.voice.train_from_directory(
            audio_dir=audio_dir,
            speaker_map=speaker_map,
            epochs=epochs,
            lr=lr,
        )
