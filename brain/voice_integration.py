"""Voice integration: enroll speakers and run the trained voice model."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from brain.speaker_encoder import SpeakerEncoder, SpeakerSample, TrainedSpeakerModel
from brain.voice_training import VoiceTrainingPipeline


class VoiceIntegrator:
    """High-level voice integration built on the speaker encoder + training pipeline."""

    def __init__(
        self,
        encoder: SpeakerEncoder,
        sample_rate: int = 16000,
        pipeline: VoiceTrainingPipeline | None = None,
        record_enabled: bool = False,
        recordings_path: str | Path | None = None,
    ) -> None:
        self.encoder = encoder
        self.sample_rate = sample_rate
        self.pipeline = pipeline if pipeline is not None else VoiceTrainingPipeline(encoder=encoder, sample_rate=sample_rate)
        self.record_enabled = bool(record_enabled)
        self.recordings: list[dict[str, Any]] = []
        self.recordings_path = Path(recordings_path) if recordings_path is not None else None

    def enroll(self, speaker_id: str, audio: bytes) -> str:
        """Enroll a speaker with a single audio sample."""
        self.pipeline.templates[speaker_id] = self.encoder.encode(audio)
        return speaker_id

    def record_conversation(
        self,
        speaker_id: str | None,
        user_text: str,
        response_text: str,
        source: str = "voice",
    ) -> dict[str, Any] | None:
        """Record one voice conversation turn (user input + agent response).

        Opt-in via the ``voice.record_conversations`` config checkbox. Entries
        are kept in memory and appended to a JSONL file when a path is configured.
        No-op when recording is disabled.
        """
        if not self.record_enabled:
            return None
        entry: dict[str, Any] = {
            "speaker_id": speaker_id,
            "source": source,
            "user": user_text,
            "response": response_text,
            "timestamp": time.time(),
        }
        self.recordings.append(entry)
        if self.recordings_path is not None:
            try:
                self.recordings_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.recordings_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry) + "\n")
            except OSError:
                # Recording must never break the conversation turn.
                pass
        return entry

    def identify(self, audio: bytes) -> str | None:
        """Return the best-matching enrolled speaker for *audio*, or None."""
        templates = self.pipeline.templates
        if not templates:
            return None
        best_speaker: str | None = None
        best_score = -1.0
        for speaker_id, template in templates.items():
            score = float(np.dot(self.encoder.encode(audio), template))
            if score > best_score:
                best_speaker = speaker_id
                best_score = score
        return best_speaker

    def train(
        self,
        samples: list[SpeakerSample],
        epochs: int = 1,
        lr: float = 0.01,
    ) -> TrainedSpeakerModel:
        """Train (or retrain) speaker models from samples."""
        return self.pipeline.train(samples, epochs=epochs, lr=lr)

    def status(self) -> dict:
        """Return voice subsystem status (enabled flag + enrolled speakers)."""
        return {
            "enabled": True,
            "sample_rate": self.sample_rate,
            "speakers": sorted(self.pipeline.templates),
            "record_conversations": self.record_enabled,
        }
