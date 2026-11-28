"""Tests for the Mark 3 agent loop — error self-diagnosis and recovery."""

from __future__ import annotations

import pytest

from brain.agent_loop import AgentLoop
from core.config import Config
from core.event_bus import EventBus
from memory.db import MemoryDB
from tools.registry import ToolRegistry, ToolResult
from tools.safe_tools import setup as tools_setup


def _ok_result(output: str = "all good") -> ToolResult:
    return ToolResult(ok=True, output=output, error=None)


def _fail_result(error: str = "boom exploded") -> ToolResult:
    return ToolResult(ok=False, output=None, error=error)


class FakeLLM:
    """Scripted LLM stub returning canned TOOL/THINK/ARGS responses."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.loaded = True
        self.prompts: list[str] = []

    @property
    def model_name(self) -> str:
        return "fake-llm"

    @property
    def model_size_mb(self) -> float:
        return 1.0

    def generate(self, prompt, max_tokens=None, temperature=None) -> str:  # noqa: ANN001
        self.prompts.append(prompt)
        if not self.responses:
            raise RuntimeError("FakeLLM exhausted")
        return self.responses.pop(0)


def _make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        name="boom",
        description="Always fails (test double).",
        parameters={"type": "object", "properties": {}},
        handler=lambda args: {"ok": False, "error": "boom exploded"},
        destructive=False,
    )
    registry.register(
        name="info",
        description="Returns a harmless info answer.",
        parameters={"type": "object", "properties": {}},
        handler=lambda args: {"ok": True, "output": "info-ok"},
        destructive=False,
    )
    return registry


def _make_loop(llm: FakeLLM, tmp_path) -> AgentLoop:
    tools_setup(
        {
            "internet": {"enabled": True},
            "agent": {
                "working_dir": "agent_workspace",
                "rate_limit_ms": 0,
                "require_confirmation": False,
                "destructive_actions": [],
            },
            "monitor": {"agent_monitor_index": 1, "input_clamped": False},
        }
    )
    registry = _make_registry()
    db = MemoryDB(str(tmp_path / "test.db"))
    loop = AgentLoop(Config({}), llm, registry, EventBus(), db)
    return loop


class TestAgentErrorDiagnosis:
    def test_tool_error_is_recorded_and_loop_recovers(self, tmp_path):
        """A failing tool must be recorded as an agent error and recovered from."""
        llm = FakeLLM(
            [
                "THINK: I will run the boom tool.\nTOOL: boom\nARGS: {}",
                "THINK: The boom tool failed, moving on.\nTOOL: none\nARGS: none\n\nRecovered from the tool failure.",
            ]
        )
        loop = _make_loop(llm, tmp_path)
        final = loop.run_turn("please run boom", source="user")

        assert "Recovered from the tool failure" in final

        errors = loop.episodic.recall(event_type="agent.error")
        assert len(errors) == 1
        assert "boom" in errors[0]["description"]
        assert errors[0]["metadata"]["tool"] == "boom"

    def test_llm_failure_is_recorded_and_returned(self, tmp_path):
        """An LLM crash must be recorded and surfaced as a friendly error."""
        class ExplodingLLM(FakeLLM):
            def generate(self, prompt, max_tokens=None, temperature=None) -> str:  # noqa: ANN001
                raise RuntimeError("model exploded")

        loop = _make_loop(ExplodingLLM([]), tmp_path)
        final = loop.run_turn("hello", source="user")
        assert "model exploded" in final

        errors = loop.episodic.recall(event_type="agent.error")
        assert len(errors) == 1
        assert errors[0]["metadata"]["tool"] == "llm.generate"

    def test_final_answer_after_successful_tool(self, tmp_path):
        """Happy path: tool succeeds, final answer is returned."""
        llm = FakeLLM(
            [
                "THINK: fetch info.\nTOOL: info\nARGS: {}",
                "THINK: done\nTOOL: none\nARGS: none\n\nHere is the info answer.",
            ]
        )
        loop = _make_loop(llm, tmp_path)
        final = loop.run_turn("get info", source="user")
        assert "Here is the info answer" in final
