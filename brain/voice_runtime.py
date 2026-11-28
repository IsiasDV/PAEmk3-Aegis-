"""Voice runtime facade: composed voice subsystem for the Mark 3 agent."""

from __future__ import annotations

from pathlib import Path

from brain.speaker_encoder import SpeakerEncoder
from brain.voice_integration import VoiceIntegrator
from brain.voice_training import VoiceTrainingPipeline


class VoiceRuntime:
    """Composed voice runtime: encoder + training pipeline + integrator."""

    def __init__(self, encoder: SpeakerEncoder, sample_rate: int = 16000, pipeline: VoiceTrainingPipeline | None = None) -> None:
        self.encoder = encoder
        self.sample_rate = sample_rate
        self.pipeline = pipeline if pipeline is not None else VoiceTrainingPipeline(encoder=encoder, sample_rate=sample_rate)
        self.integrator = VoiceIntegrator(encoder=encoder, sample_rate=sample_rate, pipeline=self.pipeline)

    @classmethod
    def from_config(cls, cfg: dict, dim: int = 64) -> "VoiceRuntime":
        """Build a voice runtime from a config dict (e.g. Config._data or plain dict)."""
        voice_cfg = cfg.get("voice", {}) if isinstance(cfg, dict) else {}
        encoder = SpeakerEncoder(dim=dim if not voice_cfg.get("dim") else int(voice_cfg.get("dim")))
        return cls(encoder=encoder, sample_rate=int(voice_cfg.get("sample_rate", 16000)))

    def train_from_directory(
        self,
        audio_dir: str | Path,
        speaker_map: dict[str, str] | None = None,
        epochs: int = 1,
        lr: float = 0.01,
    ):
        """Ingest audio from *audio_dir*, train, and return the trained model."""
        from brain.voice_training import SpeakerSample  # local import to keep module graph light

        samples = self.pipeline.ingest_directory(audio_dir=audio_dir, speaker_map=speaker_map)
        return self.pipeline.train(samples, epochs=epochs, lr=lr)

    def enroll(self, speaker_id: str, audio: bytes) -> str:
        return self.integrator.enroll(speaker_id=speaker_id, audio=audio)

    def identify(self, audio: bytes) -> str | None:
        return self.integrator.identify(audio=audio)

    def status(self) -> dict:
        status = self.integrator.status()
        status["trained"] = len(self.pipeline.templates) > 0
        return status
