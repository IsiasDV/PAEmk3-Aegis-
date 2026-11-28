"""Tests for the trainable voice speaker encoder and training pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from brain.speaker_encoder import SpeakerEncoder, SpeakerSample, TrainedSpeakerModel


def test_encode_returns_fixed_dimension_vector():
    enc = SpeakerEncoder(dim=8)
    vec = enc.encode(b"fake-audio-bytes")
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (8,)


def test_encode_is_deterministic():
    enc = SpeakerEncoder(dim=8)
    assert np.array_equal(enc.encode(b"same-audio"), enc.encode(b"same-audio"))


def test_train_creates_per_speaker_templates():
    enc = SpeakerEncoder(dim=8)
    samples = [
        SpeakerSample(speaker_id="alice", audio=b"audio-alice-1"),
        SpeakerSample(speaker_id="alice", audio=b"audio-alice-2"),
        SpeakerSample(speaker_id="bob", audio=b"audio-bob-1"),
    ]
    model = enc.train(samples, epochs=1, lr=0.01)
    assert isinstance(model, TrainedSpeakerModel)
    assert "alice" in model.templates
    assert "bob" in model.templates


def test_encode_speaker_uses_trained_template_when_available():
    enc = SpeakerEncoder(dim=8)
    samples = [SpeakerSample(speaker_id="alice", audio=b"audio-alice-1")]
    model = enc.train(samples, epochs=1, lr=0.01)
    vec = model.encode_speaker("alice", np.zeros(4, dtype=np.uint8))
    assert vec.shape == (8,)
    assert np.array_equal(vec, model.templates["alice"])
