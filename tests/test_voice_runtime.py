"""Tests for the composed voice runtime."""

from __future__ import annotations

import json

from brain.speaker_encoder import SpeakerEncoder
from brain.voice_runtime import VoiceRuntime


def test_voice_runtime_from_config_builds_runtime():
    runtime = VoiceRuntime.from_config({"voice": {"enabled": True, "sample_rate": 8000}}, dim=16)
    assert runtime.sample_rate == 8000
    assert runtime.integrator.status()["sample_rate"] == 8000


def test_voice_runtime_recording_disabled_by_default():
    runtime = VoiceRuntime.from_config({}, dim=8)
    assert runtime.record_enabled is False
    assert runtime.integrator.status()["record_conversations"] is False


def test_voice_runtime_recording_enabled_uses_recordings_path(tmp_path):
    runtime = VoiceRuntime.from_config(
        {"voice": {"enabled": True, "record_conversations": True, "recordings_path": str(tmp_path / "conv.jsonl")}},
        dim=8,
    )
    assert runtime.record_enabled is True
    assert runtime.integrator.recordings_path is not None


def test_voice_runtime_record_conversation_disabled_is_noop():
    runtime = VoiceRuntime.from_config({}, dim=8)
    assert runtime.record_conversation(speaker_id="alice", user_text="hi", response_text="hello") is None
    assert runtime.integrator.recordings == []


def test_voice_runtime_record_conversation_enabled_persists(tmp_path):
    runtime = VoiceRuntime.from_config(
        {"voice": {"enabled": True, "record_conversations": True, "recordings_path": str(tmp_path / "conv.jsonl")}},
        dim=8,
    )
    entry = runtime.record_conversation(speaker_id="alice", user_text="hi", response_text="hello there", source="gui")
    assert entry is not None
    assert entry["user"] == "hi"
    assert entry["response"] == "hello there"
    assert len(runtime.integrator.recordings) == 1
    lines = (tmp_path / "conv.jsonl").read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    assert json.loads(lines[0])["user"] == "hi"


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
