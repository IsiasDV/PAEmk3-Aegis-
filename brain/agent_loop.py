"""Agent loop: observe -> think -> choose tool -> act -> observe.

The agent loop is the core reasoning engine. It receives user input,
builds a prompt with conversation history and available tools, asks the
LLM what to do, executes any chosen tool (with confirmation for
destructive actions), feeds the result back, and repeats up to
max_steps_per_turn.

All interfaces (terminal, web, API) feed into the same agent loop and
share the same conversation memory.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

from brain.llm_interface import LLMInterface
from core.config import Config
from core.event_bus import EventBus
from core.logging_setup import get_logger
from memory.db import MemoryDB
from memory.episodic import EpisodicMemory
from tools.registry import ToolRegistry
from tools.safe_tools import (
    confirm_action,
    cancel_action,
    get_pending_confirmations,
    register_all,
    setup as tools_setup,
)
from core.kill_switch import is_kill_switch_engaged, get_kill_switch

logger = get_logger()


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _build_tool_descriptions(registry: ToolRegistry) -> str:
    """Build a text description of all available tools for the system prompt."""
    lines = []
    for t in registry.list_tools():
        params = t.get("parameters", {})
        props = params.get("properties", {})
        required = params.get("required", [])
        param_lines = []
        for pname, pinfo in props.items():
            req_marker = " (required)" if pname in required else " (optional)"
            ptype = pinfo.get("type", "any")
            pdesc = pinfo.get("description", "")
            param_lines.append(f"    {pname}: {ptype}{req_marker} - {pdesc}")
        params_str = "\n".join(param_lines) if param_lines else "    (no parameters)"
        lines.append(
            f"- {t['name']}: {t['description']}\n"
            f"  Parameters:\n{params_str}\n"
            f"  Destructive: {t.get('destructive', False)}"
        )
    return "\n".join(lines)


def _build_system_prompt(registry: ToolRegistry, conversation: list[dict[str, str]]) -> str:
    """Build the full system prompt for the LLM."""
    tools_desc = _build_tool_descriptions(registry)
    conv_lines = []
    for msg in conversation[-10:]:  # last 10 messages for context
        role = msg.get("role", "user")
        content = msg.get("content", "")
        conv_lines.append(f"{role.upper()}: {content}")
    conversation_str = "\n".join(conv_lines) if conv_lines else "(none yet)"

    return f"""You are a local AI agent running the observe -> think -> choose tool -> act -> observe loop.

You have access to the following tools:
{tools_desc}

PROTOCOL:
When you receive user input, you must:
1. THINK about what the user wants and what you know from conversation history
2. If you need to act, output exactly one TOOL call in this format:
   TOOL: <tool_name>
   ARGS: <JSON object with tool arguments>
3. Wait for the tool result (it will be fed back to you)
4. Based on the result, either call another tool or give your final answer
5. If no tool is needed, just answer directly

Format your response as:
THINK: <your reasoning>
TOOL: <tool_name or "none">
ARGS: <JSON or "none">

CONVERSATION HISTORY (most recent last):
{conversation_str}

You may make up to {{max_steps}} tool-calling steps per turn. Be concise and helpful.
All file paths are relative to the agent's working directory.
Mouse/keyboard actions are clamped to the agent's monitor unless configured otherwise.
"""
# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

_TOOL_RE = re.compile(r"TOOL:\s*(\S+)", re.IGNORECASE)
_ARGS_RE = re.compile(r"ARGS:\s*(\{.*\})", re.IGNORECASE | re.DOTALL)
_THINK_RE = re.compile(r"THINK:\s*(.*)", re.IGNORECASE | re.DOTALL)


def _parse_llm_response(response: str) -> dict[str, Any]:
    """Parse the LLM response into think/tool/args components."""
    think_match = _THINK_RE.search(response)
    tool_match = _TOOL_RE.search(response)
    args_match = _ARGS_RE.search(response)

    think = think_match.group(1).strip() if think_match else ""
    tool_name = tool_match.group(1).strip() if tool_match else "none"
    args_str = args_match.group(1).strip() if args_match else "none"

    args: dict[str, Any] = {}
    if args_str and args_str.lower() != "none":
        try:
            args = json.loads(args_str)
        except json.JSONDecodeError:
            logger.warning("Failed to parse ARGS JSON: %s", args_str)
            args = {}

    return {"think": think, "tool": tool_name, "args": args}
# ---------------------------------------------------------------------------
# AgentLoop
# ---------------------------------------------------------------------------

class AgentLoop:
    """The core agent reasoning loop."""

    def __init__(
        self,
        cfg: Config,
        llm: LLMInterface,
        registry: ToolRegistry,
        event_bus: EventBus,
        db: MemoryDB,
    ) -> None:
        self.cfg = cfg
        self.llm = llm
        self.registry = registry
        self.event_bus = event_bus
        self.db = db
        self.episodic = EpisodicMemory(db)

        agent_cfg = cfg.get("agent", {}) if isinstance(cfg, dict) else {}
        self.max_steps = int(agent_cfg.get("max_steps_per_turn", 10))
        self.require_confirmation = bool(agent_cfg.get("require_confirmation", True))

        # Conversation history shared across all interfaces
        self.conversation: list[dict[str, str]] = []

        # Pending confirmations waiting for user approval
        self.pending_confirmation: dict[str, Any] | None = None

        logger.info(
            "AgentLoop initialized: max_steps=%s confirmation=%s",
            self.max_steps, self.require_confirmation,
        )

    # ------------------------------------------------------------------
    # Conversation management
    # ------------------------------------------------------------------

    def add_user_message(self, text: str, source: str = "user") -> None:
        """Add a user message to the conversation."""
        self.conversation.append({"role": "user", "content": text, "source": source})
        self.episodic.record(
            event_type="user.input",
            description=text,
            actor=source,
        )

    def add_assistant_message(self, text: str) -> None:
        """Add an assistant message to the conversation."""
        self.conversation.append({"role": "assistant", "content": text})
        self.episodic.record(
            event_type="assistant.output",
            description=text,
            actor="agent",
        )

    def get_conversation(self) -> list[dict[str, str]]:
        """Return a copy of the conversation history."""
        return list(self.conversation)

    def clear_conversation(self) -> None:
        """Clear the conversation history."""
        self.conversation = []

    def _record_error(self, tool_name: str, error: str, step: int) -> None:
        """Record an agent error into episodic memory for later diagnosis."""
        try:
            self.episodic.record(
                event_type="agent.error",
                description=f"{tool_name} failed: {error}",
                actor="agent",
                metadata={"tool": tool_name, "step": step, "error": error},
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to record agent error episode: %s", exc)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run_turn(self, user_input: str, source: str = "user") -> str:
        """Process one user turn through the observe-think-act loop.

        Returns the final assistant response text.
        """
        self.add_user_message(user_input, source)

        # Kill switch check — halt all actions if engaged
        if is_kill_switch_engaged():
            return "Kill switch is engaged. All agent actions are stopped. Press Ctrl+Alt+K to disengage, or use the CLI kill-switch command."

        # Check if we have a pending confirmation waiting
        if self.pending_confirmation is not None:
            return self._resolve_pending_confirmation(user_input)

        step = 0
        while step < self.max_steps:
            # Kill switch check at each iteration
            if is_kill_switch_engaged():
                return "Kill switch engaged — agent actions halted."

            step += 1
            logger.info("Agent step %d/%d", step, self.max_steps)

            # Build prompt and ask LLM
            system_prompt = _build_system_prompt(self.registry, self.conversation)
            system_prompt = system_prompt.replace("{{max_steps}}", str(self.max_steps - step + 1))

            full_prompt = f"{system_prompt}\n\nUser: {user_input}\nAssistant:"

            try:
                response = self.llm.generate(full_prompt)
            except Exception as exc:  # noqa: BLE001
                logger.error("LLM generation failed: %s", exc)
                self._record_error("llm.generate", str(exc), step)
                return f"I'm sorry, I encountered an error: {exc}"

            parsed = _parse_llm_response(response)
            think = parsed["think"]
            tool_name = parsed["tool"]
            args = parsed["args"]

            logger.info("Step %d: think=%s tool=%s args=%s", step, think[:80], tool_name, args)

            # Log the think step
            self.episodic.record(
                event_type="agent.think",
                description=think,
                actor="agent",
                metadata={"step": step, "tool": tool_name},
            )

            if tool_name == "none" or not tool_name:
                # No tool needed - final answer
                final_answer = self._extract_final_answer(response, think)
                self.add_assistant_message(final_answer)
                return final_answer

            # Check if tool exists
            tool_def = self.registry.get(tool_name)
            if tool_def is None:
                error_msg = f"Unknown tool: {tool_name}. Available tools: {', '.join(self.registry.tool_names)}"
                self.conversation.append({"role": "system", "content": f"Error: {error_msg}"})
                continue

            # Check if destructive and needs confirmation
            if tool_def.destructive and self.require_confirmation:
                action_id = str(uuid.uuid4())[:8]
                self.pending_confirmation = {
                    "id": action_id,
                    "tool": tool_name,
                    "args": args,
                    "think": think,
                }
                return (
                    f"I need your confirmation before running '{tool_name}'.\n"
                    f"Reasoning: {think}\n"
                    f"Tool: {tool_name}\n"
                    f"Args: {json.dumps(args)}\n"
                    f"\nReply 'confirm {action_id}' to approve, or 'cancel {action_id}' to reject."
                )

            # Kill switch check before executing any tool
            if is_kill_switch_engaged():
                return "Kill switch engaged — tool execution halted."

            # Execute the tool
            result = self.registry.call(tool_name, args)

            # Feed result back to conversation
            result_str = json.dumps(result.to_dict() if hasattr(result, "to_dict") else result)
            self.conversation.append({
                "role": "system",
                "content": f"Tool result for {tool_name}: {result_str}",
            })

            if getattr(result, "ok", True) is False:
                error_str = str(getattr(result, "error", "unknown error") or "unknown error")
                self._record_error(tool_name, error_str, step)
                self.conversation.append({
                    "role": "system",
                    "content": (
                        f"Tool error for {tool_name}: {error_str}. "
                        "Diagnose the cause from the error details and available tools "
                        "(e.g. logs.read, memory.read), then retry or ask the user for help."
                    ),
                })

            self.episodic.record(
                event_type="agent.tool_result",
                description=f"{tool_name}: {result_str[:200]}",
                actor="agent",
                metadata={"tool": tool_name, "ok": result.ok if hasattr(result, 'ok') else None},
            )

        # Max steps reached
        final_answer = (
            f"I've reached the maximum of {self.max_steps} steps for this turn. "
            f"Here's what I've done so far. Please let me know how to proceed."
        )
        self.add_assistant_message(final_answer)
        return final_answer
    # ------------------------------------------------------------------
    # Confirmation handling
    # ------------------------------------------------------------------

    def _resolve_pending_confirmation(self, user_input: str) -> str:
        """Handle a user's response to a pending confirmation request."""
        text = user_input.strip().lower()
        pending = self.pending_confirmation
        action_id = pending["id"]

        if text.startswith(f"confirm {action_id}") or text == f"confirm {action_id}":
            # Approve the action
            confirm_action(action_id)
            tool_name = pending["tool"]
            args = pending["args"]
            think = pending["think"]
            self.pending_confirmation = None

            logger.info("User confirmed action %s: %s", action_id, tool_name)
            result = self.registry.call(tool_name, args)

            result_str = json.dumps(result.to_dict() if hasattr(result, "to_dict") else result)
            self.conversation.append({
                "role": "system",
                "content": f"Tool result for {tool_name} (confirmed): {result_str}",
            })

            # Continue the loop - ask LLM what to do next
            return self._continue_after_tool(result)

        elif text.startswith(f"cancel {action_id}") or text == f"cancel {action_id}":
            cancel_action(action_id)
            self.pending_confirmation = None
            msg = "Action cancelled by user."
            self.add_assistant_message(msg)
            return msg

        else:
            return (
                f"Please reply 'confirm {action_id}' to approve or 'cancel {action_id}' to reject."
            )
    def _continue_after_tool(self, result) -> str:
        """Continue the agent loop after a tool result has been added."""
        step = 0
        while step < self.max_steps:
            # Kill switch check at each iteration
            if is_kill_switch_engaged():
                return "Kill switch engaged — agent actions halted."

            step += 1
            system_prompt = _build_system_prompt(self.registry, self.conversation)
            system_prompt = system_prompt.replace("{{max_steps}}", str(self.max_steps - step + 1))

            # Find the last user input to continue from
            last_user = ""
            for msg in reversed(self.conversation):
                if msg.get("role") == "user":
                    last_user = msg.get("content", "")
                    break

            full_prompt = f"{system_prompt}\n\nUser: {last_user}\nAssistant:"

            try:
                response = self.llm.generate(full_prompt)
            except Exception as exc:  # noqa: BLE001
                logger.error("LLM generation failed: %s", exc)
                self._record_error("llm.generate", str(exc), step)
                return f"I'm sorry, I encountered an error: {exc}"

            parsed = _parse_llm_response(response)
            think = parsed["think"]
            tool_name = parsed["tool"]
            args = parsed["args"]

            logger.info("Continue step %d: think=%s tool=%s", step, think[:80], tool_name)

            self.episodic.record(
                event_type="agent.think",
                description=think,
                actor="agent",
                metadata={"step": step, "tool": tool_name},
            )

            if tool_name == "none" or not tool_name:
                final_answer = self._extract_final_answer(response, think)
                self.add_assistant_message(final_answer)
                return final_answer

            tool_def = self.registry.get(tool_name)
            if tool_def is None:
                error_msg = f"Unknown tool: {tool_name}"
                self.conversation.append({"role": "system", "content": f"Error: {error_msg}"})
                continue

            if tool_def.destructive and self.require_confirmation:
                action_id = str(uuid.uuid4())[:8]
                self.pending_confirmation = {
                    "id": action_id,
                    "tool": tool_name,
                    "args": args,
                    "think": think,
                }
                return (
                    f"I need your confirmation before running '{tool_name}'.\n"
                    f"Reasoning: {think}\n"
                    f"Tool: {tool_name}\n"
                    f"Args: {json.dumps(args)}\n"
                    f"\nReply 'confirm {action_id}' to approve, or 'cancel {action_id}' to reject."
                )

            result = self.registry.call(tool_name, args)
            result_str = json.dumps(result.to_dict() if hasattr(result, "to_dict") else result)
            self.conversation.append({
                "role": "system",
                "content": f"Tool result for {tool_name}: {result_str}",
            })

            if getattr(result, "ok", True) is False:
                error_str = str(getattr(result, "error", "unknown error") or "unknown error")
                self._record_error(tool_name, error_str, step)
                self.conversation.append({
                    "role": "system",
                    "content": (
                        f"Tool error for {tool_name}: {error_str}. "
                        "Diagnose the cause from the error details and available tools "
                        "(e.g. logs.read, memory.read), then retry or ask the user for help."
                    ),
                })

        final_answer = (
            f"I've reached the maximum of {self.max_steps} steps for this turn."
        )
        self.add_assistant_message(final_answer)
        return final_answer

    def _extract_final_answer(self, response: str, think: str) -> str:
        """Extract the final answer from an LLM response."""
        # Remove THINK/TOOL/ARGS lines to get the clean answer
        lines = response.split("\n")
        answer_lines = []
        skip = False
        for line in lines:
            stripped = line.strip()
            if stripped.upper().startswith(("THINK:", "TOOL:", "ARGS:")):
                skip = True
                continue
            if skip and stripped and not stripped.startswith(("{", "[")):
                skip = False
            if not skip:
                answer_lines.append(line)
        answer = "\n".join(answer_lines).strip()
        if not answer:
            answer = think or "I've completed your request."
        return answer

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """Return agent status for display."""
        return {
            "max_steps": self.max_steps,
            "conversation_length": len(self.conversation),
            "pending_confirmation": self.pending_confirmation is not None,
            "tools": len(self.registry.tool_names),
            "llm_loaded": self.llm.loaded,
        }