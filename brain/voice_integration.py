"""Voice integration: enroll speakers and run the trained voice model."""

from __future__ import annotations

import numpy as np

from brain.speaker_encoder import SpeakerEncoder, SpeakerSample, TrainedSpeakerModel
from brain.voice_training import VoiceTrainingPipeline


class VoiceIntegrator:
    """High-level voice integration built on the speaker encoder + training pipeline."""

    def __init__(self, encoder: SpeakerEncoder, sample_rate: int = 16000, pipeline: VoiceTrainingPipeline | None = None) -> None:
        self.encoder = encoder
        self.sample_rate = sample_rate
        self.pipeline = pipeline if pipeline is not None else VoiceTrainingPipeline(encoder=encoder, sample_rate=sample_rate)

    def enroll(self, speaker_id: str, audio: bytes) -> str:
        """Enroll a speaker with a single audio sample."""
        self.pipeline.templates[speaker_id] = self.encoder.encode(audio)
        return speaker_id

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
        }
