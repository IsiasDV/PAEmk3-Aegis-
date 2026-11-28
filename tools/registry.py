"""Tool registry for the Aegis agent.

Tools are the only actions the agent may take. Each tool has a name, a
human-readable description, a JSON Schema-like parameter spec, and an async
handler. The registry tracks whether a tool is "destructive" (requires
confirmation before execution) and logs every call.

Usage:
    registry = ToolRegistry()
    registry.register("shell.run", handler=run_shell, description="...", destructive=False)
    result = registry.call("shell.run", {"command": "echo hello"})
"""

from __future__ import annotations

import time
from typing import Any, Callable

from core.logging_setup import get_logger
from core.kill_switch import is_kill_switch_engaged

logger = get_logger()


class ToolResult:
    """Result of a tool call."""

    def __init__(
        self,
        ok: bool,
        output: Any = None,
        error: str | None = None,
    ) -> None:
        self.ok = ok
        self.output = output
        self.error = error
        self.timestamp = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "output": self.output,
            "error": self.error,
            "timestamp": self.timestamp,
        }


class ToolDef:
    """Definition of a single tool."""

    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Callable[[dict[str, Any]], ToolResult],
        destructive: bool = False,
    ) -> None:
        self.name = name
        self.description = description
        self.parameters = parameters
        self.handler = handler
        self.destructive = destructive
        self.call_count = 0
        self.last_called: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "destructive": self.destructive,
            "call_count": self.call_count,
        }

    def call(self, args: dict[str, Any]) -> ToolResult:
        self.call_count += 1
        self.last_called = time.time()

        # Kill switch check — block all tool actions when engaged
        if is_kill_switch_engaged():
            logger.warning("TOOL BLOCKED %s — kill switch engaged", self.name)
            return ToolResult(ok=False, error="Kill switch engaged — tool execution blocked")

        logger.info("TOOL CALL %s args=%s", self.name, args)
        try:
            result = self.handler(args)
            # Handlers may return a dict or a ToolResult; normalize
            if isinstance(result, dict):
                result = ToolResult(
                    ok=result.get("ok", False),
                    output=result.get("output"),
                    error=result.get("error"),
                )
            logger.info("TOOL RESULT %s ok=%s", self.name, result.ok)
            return result
        except Exception as exc:  # noqa: BLE001 - surface tool errors
            logger.error("TOOL ERROR %s: %s", self.name, exc)
            return ToolResult(ok=False, error=str(exc))


class ToolRegistry:
    """Registry of all tools available to the agent."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDef] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Callable[[dict[str, Any]], ToolResult],
        destructive: bool = False,
    ) -> None:
        """Register a tool."""
        self._tools[name] = ToolDef(
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
            destructive=destructive,
        )
        logger.info("Registered tool: %s (destructive=%s)", name, destructive)

    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        """Call a registered tool by name with *args*."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(ok=False, error=f"Unknown tool: {name}")
        return tool.call(args)

    def list_tools(self) -> list[dict[str, Any]]:
        """Return all tool definitions (for the LLM to choose from)."""
        return [t.to_dict() for t in self._tools.values()]

    def get(self, name: str) -> ToolDef | None:
        return self._tools.get(name)

    def is_destructive(self, name: str) -> bool:
        tool = self._tools.get(name)
        return bool(tool and tool.destructive)

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())