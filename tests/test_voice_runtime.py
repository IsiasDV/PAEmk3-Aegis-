"""Tests for the composed voice runtime."""

from __future__ import annotations

from brain.speaker_encoder import SpeakerEncoder
from brain.voice_runtime import VoiceRuntime


def test_voice_runtime_from_config_builds_runtime():
    runtime = VoiceRuntime.from_config({"voice": {"enabled": True, "sample_rate": 8000}}, dim=16)
    assert runtime.sample_rate == 8000
    assert runtime.integrator.status()["sample_rate"] == 8000


def test_voice_runtime_train_from_directory(tmp_path):
    runtime = VoiceRuntime.from_config({}, dim=8)
    (tmp_path / "a1.wav").write_bytes(b"audio-a1")
    model = runtime.train_from_directory(tmp_path, speaker_map={"a1": "alice"})
    assert "alice" in runtime.status()["speakers"]


def test_voice_runtime_enroll_and_status():
    runtime = VoiceRuntime.from_config({}, dim=8)
    runtime.enroll("alice", b"audio-alice")
    status = runtime.status()
    assert status["trained"] is True
    assert status["speakers"] == ["alice"]
