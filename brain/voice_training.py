"""Voice training pipeline: ingest audio samples and train speaker models."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from brain.speaker_encoder import SpeakerEncoder, SpeakerSample, TrainedSpeakerModel


class VoiceTrainingPipeline:
    """Ingests audio files and trains per-speaker models via the encoder."""

    def __init__(self, encoder: SpeakerEncoder, sample_rate: int = 16000) -> None:
        self.encoder = encoder
        self.sample_rate = sample_rate
        self.templates: dict[str, np.ndarray] = {}

    def ingest_directory(
        self,
        audio_dir: str | Path,
        speaker_map: dict[str, str] | None = None,
    ) -> list[SpeakerSample]:
        """Walk *audio_dir* for .wav files and build speaker samples.

        Speaker labels come from *speaker_map* (filename prefix -> speaker id);
        otherwise the filename stem is used as the speaker id.
        """
        audio_path = Path(audio_dir)
        samples: list[SpeakerSample] = []
        for wav_path in sorted(audio_path.rglob("*.wav")):
            speaker_id = speaker_map.get(wav_path.stem, wav_path.stem) if speaker_map else wav_path.stem
            samples.append(SpeakerSample(speaker_id=speaker_id, audio=wav_path.read_bytes()))
        return samples

    def train(self, samples: list[SpeakerSample], epochs: int = 1, lr: float = 0.01) -> TrainedSpeakerModel:
        """Train a speaker model from ingested samples."""
        model = self.encoder.train(samples, epochs=epochs, lr=lr)
        self.templates = dict(model.templates)
        return model

    def save(self, path: str | Path) -> None:
        """Persist trained speaker templates to a .npz file."""
        np.savez(str(path), **{f"tpl_{k}": v for k, v in self.templates.items()})

    def load(self, path: str | Path) -> None:
        """Load trained speaker templates from a .npz file."""
        data = np.load(str(path))
        self.templates = {k[4:]: v for k, v in data.items()}
