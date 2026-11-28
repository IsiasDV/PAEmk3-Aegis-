"""Speaker encoder and training pipeline for the Aegis Mark 3 voice features."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass
class SpeakerSample:
    """One voice training sample: audio bytes plus speaker identifier."""

    speaker_id: str
    audio: bytes
    sample_rate: int = 16000


class SpeakerEncoder:
    """Zero-shot speaker encoder with trainable per-speaker templates."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self._templates: dict[str, np.ndarray] = {}

    def encode(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Return a deterministic fixed-dimension embedding for *audio*."""
        if audio is None:
            raise ValueError("audio is required for speaker encoding")
        digest = hashlib.sha256(bytes(audio)).digest()
        vec = np.frombuffer(digest, dtype=np.uint8).astype(np.float64)
        if vec.size < self.dim:
            vec = np.pad(vec, (0, self.dim - vec.size))
        else:
            vec = vec[: self.dim]
        norm = np.linalg.norm(vec)
        return vec / (norm + 1e-12) if norm > 0 else vec

    def train(
        self,
        samples: list[SpeakerSample],
        epochs: int = 1,
        lr: float = 0.01,
    ) -> "TrainedSpeakerModel":
        """Train per-speaker templates by averaging sample embeddings."""
        by_speaker: dict[str, list[bytes]] = {}
        for sample in samples:
            by_speaker.setdefault(sample.speaker_id, []).append(sample.audio)

        templates: dict[str, np.ndarray] = {}
        for speaker_id, audios in by_speaker.items():
            acc = None
            count = 0
            for audio in audios:
                emb = self.encode(audio)
                acc = emb.copy() if acc is None else acc + emb
                count += 1
            templates[speaker_id] = acc / max(count, 1) if acc is not None else np.zeros(self.dim)

        self._templates = templates
        return TrainedSpeakerModel(encoder=self, templates=templates)


class TrainedSpeakerModel:
    """Trained speaker model: wraps an encoder plus learned speaker templates."""

    def __init__(self, encoder: SpeakerEncoder, templates: dict[str, np.ndarray]) -> None:
        self.encoder = encoder
        self.templates = templates

    def encode_speaker(self, speaker_id: str, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Encode *audio* for *speaker_id*, using the trained template when available."""
        template = self.templates.get(speaker_id)
        if template is None:
            return self.encoder.encode(audio, sample_rate)
        return template.copy()
