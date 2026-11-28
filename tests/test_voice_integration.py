"""Tests for the voice integration layer (enroll / identify / train / status)."""

from __future__ import annotations

from brain.speaker_encoder import SpeakerEncoder
from brain.voice_integration import VoiceIntegrator


def test_voice_integrator_enroll_registers_speaker():
    integrator = VoiceIntegrator(encoder=SpeakerEncoder(dim=8))
    speaker_id = integrator.enroll("alice", b"audio-alice")
    assert speaker_id == "alice"
    assert "alice" in integrator.status()["speakers"]


def test_voice_integrator_identify_returns_best_match():
    integrator = VoiceIntegrator(encoder=SpeakerEncoder(dim=8))
    integrator.enroll("alice", b"audio-alice")
    integrator.enroll("bob", b"audio-bob")
    assert integrator.identify(b"audio-alice") == "alice"
    assert integrator.identify(b"audio-bob") == "bob"


def test_voice_integrator_identify_returns_none_when_no_speakers_enrolled():
    integrator = VoiceIntegrator(encoder=SpeakerEncoder(dim=8))
    assert integrator.identify(b"audio-unknown") is None


def test_voice_integrator_status_reflects_enrolled_speakers():
    integrator = VoiceIntegrator(encoder=SpeakerEncoder(dim=8))
    status = integrator.status()
    assert status["enabled"] is True
    assert status["sample_rate"] == 16000
    assert status["speakers"] == []
    assert status["record_conversations"] is False
    integrator.enroll("carol", b"audio-carol")
    status = integrator.status()
    assert status["enabled"] is True
    assert status["speakers"] == ["carol"]
