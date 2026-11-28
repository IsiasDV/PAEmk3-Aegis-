"""Tests for the agent-voice bridge."""

from __future__ import annotations

from brain.agent_voice_bridge import AgentVoiceBridge
from brain.speaker_encoder import SpeakerEncoder
from brain.voice_runtime import VoiceRuntime


class _FakeAgent:
    def status(self) -> dict:
        return {
            "max_steps": 10,
            "conversation_length": 0,
            "pending_confirmation": False,
            "tools": 3,
            "llm_loaded": True,
        }


def test_bridge_status_merges_agent_and_voice_status():
    agent = _FakeAgent()
    bridge = AgentVoiceBridge(agent=agent, voice=VoiceRuntime.from_config({}, dim=8))
    status = bridge.status()
    assert status["max_steps"] == 10
    assert status["voice"]["enabled"] is True
    assert status["voice"]["speakers"] == []


def test_bridge_enroll_and_identify_delegate_to_voice_runtime():
    bridge = AgentVoiceBridge(agent=_FakeAgent(), voice=VoiceRuntime.from_config({}, dim=8))
    bridge.enroll("alice", b"audio-alice")
    assert bridge.identify(b"audio-alice") == "alice"
