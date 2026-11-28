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


class _FakeAgentWithTurn:
    def __init__(self) -> None:
        self.last_input: str | None = None
        self.last_source: str | None = None

    def status(self) -> dict:
        return {
            "max_steps": 10,
            "conversation_length": 0,
            "pending_confirmation": False,
            "tools": 3,
            "llm_loaded": True,
        }

    def run_turn(self, user_input: str, source: str = "user") -> str:
        self.last_input = user_input
        self.last_source = source
        return "The answer"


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


def test_bridge_run_turn_records_conversation(tmp_path):
    agent = _FakeAgentWithTurn()
    bridge = AgentVoiceBridge(
        agent=agent,
        voice=VoiceRuntime.from_config(
            {"voice": {"enabled": True, "record_conversations": True, "recordings_path": str(tmp_path / "conv.jsonl")}},
            dim=8,
        ),
    )
    response = bridge.run_turn("what time is it", source="gui")
    assert response == "The answer"
    assert agent.last_input == "what time is it"
    assert agent.last_source == "gui"
    assert len(bridge.voice.integrator.recordings) == 1
    assert bridge.voice.integrator.recordings[0]["user"] == "what time is it"


def test_bridge_run_turn_skips_recording_when_disabled():
    agent = _FakeAgentWithTurn()
    bridge = AgentVoiceBridge(agent=agent, voice=VoiceRuntime.from_config({}, dim=8))
    response = bridge.run_turn("hello", source="gui")
    assert response == "The answer"
    assert bridge.voice.integrator.recordings == []