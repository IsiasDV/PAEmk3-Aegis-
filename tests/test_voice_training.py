"""Tests for the voice training pipeline (audio ingestion + training)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from brain.speaker_encoder import SpeakerEncoder, SpeakerSample
from brain.voice_training import VoiceTrainingPipeline


def _write_wav(directory: Path, name: str, payload: bytes = b"fake-wav-audio") -> Path:
    wav_path = directory / name
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path.write_bytes(payload)
    return wav_path


def test_ingest_directory_builds_samples_with_speaker_map(tmp_path: Path):
    pipeline = VoiceTrainingPipeline(encoder=SpeakerEncoder(dim=8))
    _write_wav(tmp_path, "a1.wav", b"audio-a1")
    _write_wav(tmp_path, "a2.wav", b"audio-a2")
    _write_wav(tmp_path, "b1.wav", b"audio-b1")

    samples = pipeline.ingest_directory(tmp_path, speaker_map={"a1": "alice", "a2": "alice", "b1": "bob"})
    assert len(samples) == 3
    assert {s.speaker_id for s in samples} == {"alice", "bob"}


def test_ingest_directory_defaults_speaker_to_filename_stem(tmp_path: Path):
    pipeline = VoiceTrainingPipeline(encoder=SpeakerEncoder(dim=8))
    _write_wav(tmp_path, "carol/clip9.wav")
    samples = pipeline.ingest_directory(tmp_path)
    assert len(samples) == 1
    assert samples[0].speaker_id == "clip9"


def test_train_returns_trained_model_and_templates():
    pipeline = VoiceTrainingPipeline(encoder=SpeakerEncoder(dim=8))
    samples = [
        SpeakerSample(speaker_id="alice", audio=b"a1"),
        SpeakerSample(speaker_id="alice", audio=b"a2"),
    ]
    model = pipeline.train(samples, epochs=1, lr=0.01)
    assert "alice" in pipeline.templates


def test_save_load_templates_roundtrip(tmp_path: Path):
    pipeline = VoiceTrainingPipeline(encoder=SpeakerEncoder(dim=8))
    pipeline.templates = {"alice": np.zeros(8, dtype=np.float64)}
    save_path = tmp_path / "templates.npz"
    pipeline.save(save_path)
    pipeline2 = VoiceTrainingPipeline(encoder=SpeakerEncoder(dim=8))
    pipeline2.load(save_path)
    assert set(pipeline2.templates) == {"alice"}
