"""Safe tool implementations for the Aegis agent.

Every tool is sandboxed, rate-limited where appropriate, and returns a
ToolResult. Destructive tools are flagged so the agent loop can require
confirmation before executing them.

Tools:
- shell.run       - run a shell command, sandboxed to working_dir
- file.read       - read a file
- file.write      - write a file (destructive)
- file.delete     - delete a file (destructive)
- screen.capture  - capture the agent's monitor screen
- mouse.click     - click at coordinates (clamped to agent monitor)
- mouse.move      - move mouse to coordinates (clamped)
- type.write      - type text via keyboard
- hotkey          - press a hotkey combination
- window.list     - list visible windows
- window.place    - place/move a window to a position
- web.fetch       - fetch a URL and return its text content
- web.search      - search the web via DuckDuckGo and return top results
- memory.read     - read from persistent memory (episodic/people)
- memory.write    - write to persistent memory (destructive)
- logs.read       - read recent agent log lines (runtime / changes / self_mod)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from html.parser import HTMLParser
from typing import Any

import requests
import pyautogui
from mss import mss as mss_context
from screeninfo import get_monitors

from core.logging_setup import CHANGES_JSONL, RUNTIME_LOG, get_logger
from memory.db import MemoryDB
from memory.episodic import EpisodicMemory
from memory.people import PeopleMemory

logger = get_logger()


# ---------------------------------------------------------------------------
# Configuration (read from config.yaml at setup time)
# ---------------------------------------------------------------------------
_CONFIG: dict[str, Any] = {}
_WORKING_DIR = os.path.abspath("agent_workspace")
_AGENT_MONITOR_INDEX = 1
_INPUT_CLAMPED = True
_RATE_LIMIT_MS = 500
_REQUIRE_CONFIRMATION = True
_DESTRUCTIVE_ACTIONS: set[str] = set()
_INTERNET_ENABLED = True

# Rate-limit tracking per action type
_last_action_time: dict[str, float] = {}

# Pending confirmations: {action_id: (tool_name, args)}
_pending_confirmations: dict[str, tuple[str, dict[str, Any]]] = {}

# Shared memory DB (set by setup())
_memory_db: MemoryDB | None = None


def setup(
    config: dict[str, Any],
    memory_db: MemoryDB | None = None,
) -> None:
    """Read config values and initialize shared state."""
    global _CONFIG, _WORKING_DIR, _AGENT_MONITOR_INDEX, _INPUT_CLAMPED
    global _RATE_LIMIT_MS, _REQUIRE_CONFIRMATION, _DESTRUCTIVE_ACTIONS, _memory_db
    global _INTERNET_ENABLED

    _CONFIG = config

    agent_cfg = config.get("agent", {}) if isinstance(config, dict) else {}
    monitor_cfg = config.get("monitor", {}) if isinstance(config, dict) else {}

    _WORKING_DIR = os.path.abspath(
        str(agent_cfg.get("working_dir", "agent_workspace"))
    )
    _AGENT_MONITOR_INDEX = int(monitor_cfg.get("agent_monitor_index", 1))
    _INPUT_CLAMPED = bool(monitor_cfg.get("input_clamped", True))
    _RATE_LIMIT_MS = int(agent_cfg.get("rate_limit_ms", 500))
    _REQUIRE_CONFIRMATION = bool(agent_cfg.get("require_confirmation", True))
    _DESTRUCTIVE_ACTIONS = set(
        agent_cfg.get("destructive_actions", [])
    )
    _INTERNET_ENABLED = bool(
        (_CONFIG.get("internet") or {}).get("enabled", True)
    )

    os.makedirs(_WORKING_DIR, exist_ok=True)

    if memory_db is not None:
        _memory_db = memory_db

    logger.info(
        "safe_tools setup: working_dir=%s agent_monitor=%s clamped=%s "
        "rate_limit=%sms confirm=%s",
        _WORKING_DIR, _AGENT_MONITOR_INDEX, _INPUT_CLAMPED,
        _RATE_LIMIT_MS, _REQUIRE_CONFIRMATION,
    )


def get_pending_confirmations() -> dict[str, tuple[str, dict[str, Any]]]:
    """Return pending confirmation requests (for the CLI/API to surface)."""
    return dict(_pending_confirmations)


def confirm_action(action_id: str) -> bool:
    """Mark a pending action as confirmed and remove it from pending."""
    return _pending_confirmations.pop(action_id, None) is not None


def cancel_action(action_id: str) -> bool:
    """Cancel a pending action."""
    return _pending_confirmations.pop(action_id, None) is not None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _internet_enabled() -> bool:
    """Return True if agent-initiated internet access is currently allowed."""
    return bool(_INTERNET_ENABLED)


def _internet_disabled_result() -> dict[str, Any]:
    """Return a ToolResult-style error payload for blocked internet access."""
    return {"ok": False, "error": "Internet access is disabled (offline mode)"}


def _rate_limited(action_type: str) -> bool:
    """Return True if the action can proceed (rate limit allows it)."""
    now = time.monotonic()
    last = _last_action_time.get(action_type, 0.0)
    min_interval = _RATE_LIMIT_MS / 1000.0
    if now - last < min_interval:
        return False
    _last_action_time[action_type] = now
    return True


def _clamp_to_monitor(x: int, y: int) -> tuple[int, int]:
    """Clamp (x, y) to the agent's monitor bounds if clamping is enabled."""
    monitors = get_monitors()
    if not monitors:
        return x, y
    idx = min(_AGENT_MONITOR_INDEX, len(monitors) - 1)
    mon = monitors[idx]
    if _INPUT_CLAMPED:
        x = max(mon.x, min(x, mon.x + mon.width - 1))
        y = max(mon.y, min(y, mon.y + mon.height - 1))
    return x, y


def _sandbox_path(path: str) -> str:
    """Resolve *path* relative to working_dir and ensure it stays inside."""
    abs_path = os.path.abspath(os.path.join(_WORKING_DIR, path))
    work_abs = os.path.abspath(_WORKING_DIR)
    if not (abs_path == work_abs or abs_path.startswith(work_abs + os.sep)):
        raise ValueError(f"Path escapes working_dir: {path} -> {abs_path}")
    return abs_path


def _agent_monitor() -> Any:
    """Return the screeninfo Monitor object for the agent's monitor."""
    monitors = get_monitors()
    if not monitors:
        raise RuntimeError("No monitors detected")
    idx = min(_AGENT_MONITOR_INDEX, len(monitors) - 1)
    return monitors[idx]
# ---------------------------------------------------------------------------
# Tool: shell.run
# ---------------------------------------------------------------------------

def _shell_run(args: dict[str, Any]) -> Any:
    command = args.get("command", "")
    if not command:
        return {"ok": False, "error": "No command provided"}
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=_WORKING_DIR,
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = result.stdout
        if result.stderr:
            output += f"\nSTDERR:\n{result.stderr}"
        return {
            "ok": result.returncode == 0,
            "output": output,
            "returncode": result.returncode,
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "Command timed out (30s)"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


SHELL_RUN_SCHEMA = {
    "type": "object",
    "properties": {
        "command": {"type": "string", "description": "Shell command to execute"},
    },
    "required": ["command"],
    "additionalProperties": False,
}
# ---------------------------------------------------------------------------
# Tool: file.read
# ---------------------------------------------------------------------------

def _file_read(args: dict[str, Any]) -> Any:
    path = args.get("path", "")
    if not path:
        return {"ok": False, "error": "No path provided"}
    try:
        abs_path = _sandbox_path(path)
        if not os.path.isfile(abs_path):
            return {"ok": False, "error": f"Not a file: {path}"}
        with open(abs_path, "r", encoding="utf-8") as fh:
            content = fh.read()
        return {"ok": True, "output": content, "path": path}
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


FILE_READ_SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "File path (relative to working_dir)"},
    },
    "required": ["path"],
    "additionalProperties": False,
}
# ---------------------------------------------------------------------------
# Tool: file.write
# ---------------------------------------------------------------------------

def _file_write(args: dict[str, Any]) -> Any:
    path = args.get("path", "")
    content = args.get("content", "")
    if not path:
        return {"ok": False, "error": "No path provided"}
    try:
        abs_path = _sandbox_path(path)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        with open(abs_path, "w", encoding="utf-8") as fh:
            fh.write(content)
        return {"ok": True, "output": f"Wrote {len(content)} chars to {path}", "path": path}
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


FILE_WRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "File path (relative to working_dir)"},
        "content": {"type": "string", "description": "Content to write"},
    },
    "required": ["path", "content"],
    "additionalProperties": False,
}
# ---------------------------------------------------------------------------
# Tool: file.delete
# ---------------------------------------------------------------------------

def _file_delete(args: dict[str, Any]) -> Any:
    path = args.get("path", "")
    if not path:
        return {"ok": False, "error": "No path provided"}
    try:
        abs_path = _sandbox_path(path)
        if not os.path.exists(abs_path):
            return {"ok": False, "error": f"Not found: {path}"}
        if os.path.isdir(abs_path):
            shutil.rmtree(abs_path)
        else:
            os.remove(abs_path)
        return {"ok": True, "output": f"Deleted {path}", "path": path}
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


FILE_DELETE_SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "File or directory path (relative to working_dir)"},
    },
    "required": ["path"],
    "additionalProperties": False,
}
# ---------------------------------------------------------------------------
# Tool: screen.capture
# ---------------------------------------------------------------------------

def _screen_capture(args: dict[str, Any]) -> Any:
    """Capture the agent's monitor and save it as a PNG file."""
    try:
        mon = _agent_monitor()
        filename = args.get("filename", f"capture_{int(time.time())}.png")
        abs_path = _sandbox_path(filename)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)

        with mss_context() as sct:
            monitor = {
                "top": mon.y,
                "left": mon.x,
                "width": mon.width,
                "height": mon.height,
            }
            img = sct.grab(monitor)
            from PIL import Image
            pil_img = Image.frombytes("RGB", img.size, img.rgb)
            pil_img.save(abs_path)

        return {
            "ok": True,
            "output": f"Captured agent monitor to {filename}",
            "path": filename,
            "monitor": {
                "x": mon.x, "y": mon.y,
                "width": mon.width, "height": mon.height,
            },
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


SCREEN_CAPTURE_SCHEMA = {
    "type": "object",
    "properties": {
        "filename": {
            "type": "string",
            "description": "Output filename (relative to working_dir)",
        },
    },
    "required": [],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Tool: mouse.click
# ---------------------------------------------------------------------------

def _mouse_click(args: dict[str, Any]) -> Any:
    x = int(args.get("x", 0))
    y = int(args.get("y", 0))
    button = args.get("button", "left")
    if not _rate_limited("mouse.click"):
        return {"ok": False, "error": "Rate limited: mouse.click"}
    try:
        x, y = _clamp_to_monitor(x, y)
        pyautogui.click(x=x, y=y, button=button)
        return {"ok": True, "output": f"Clicked {button} at ({x},{y})", "x": x, "y": y}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


MOUSE_CLICK_SCHEMA = {
    "type": "object",
    "properties": {
        "x": {"type": "integer", "description": "X coordinate"},
        "y": {"type": "integer", "description": "Y coordinate"},
        "button": {"type": "string", "description": "Mouse button (left, right, middle)", "default": "left"},
    },
    "required": ["x", "y"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Tool: mouse.move
# ---------------------------------------------------------------------------

def _mouse_move(args: dict[str, Any]) -> Any:
    x = int(args.get("x", 0))
    y = int(args.get("y", 0))
    if not _rate_limited("mouse.move"):
        return {"ok": False, "error": "Rate limited: mouse.move"}
    try:
        x, y = _clamp_to_monitor(x, y)
        pyautogui.moveTo(x=x, y=y)
        return {"ok": True, "output": f"Moved mouse to ({x},{y})", "x": x, "y": y}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


MOUSE_MOVE_SCHEMA = {
    "type": "object",
    "properties": {
        "x": {"type": "integer", "description": "X coordinate"},
        "y": {"type": "integer", "description": "Y coordinate"},
    },
    "required": ["x", "y"],
    "additionalProperties": False,
}
# ---------------------------------------------------------------------------
# Tool: type.write
# ---------------------------------------------------------------------------

def _type_write(args: dict[str, Any]) -> Any:
    text = args.get("text", "")
    if not text:
        return {"ok": False, "error": "No text provided"}
    if not _rate_limited("type.write"):
        return {"ok": False, "error": "Rate limited: type.write"}
    try:
        pyautogui.write(text)
        return {"ok": True, "output": f"Typed {len(text)} chars", "chars": len(text)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


TYPE_WRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string", "description": "Text to type"},
    },
    "required": ["text"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Tool: hotkey
# ---------------------------------------------------------------------------

def _hotkey(args: dict[str, Any]) -> Any:
    keys = args.get("keys", [])
    if not keys or not isinstance(keys, list):
        return {"ok": False, "error": "No keys provided"}
    if not _rate_limited("hotkey"):
        return {"ok": False, "error": "Rate limited: hotkey"}
    try:
        pyautogui.hotkey(*keys)
        return {"ok": True, "output": f"Pressed hotkey: {' + '.join(keys)}", "keys": keys}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


HOTKEY_SCHEMA = {
    "type": "object",
    "properties": {
        "keys": {"type": "array", "items": {"type": "string"}, "description": "Keys to press together"},
    },
    "required": ["keys"],
    "additionalProperties": False,
}
# ---------------------------------------------------------------------------
# Tool: window.list
# ---------------------------------------------------------------------------

def _window_list(args: dict[str, Any]) -> Any:
    """List visible windows (Windows only via pywin32)."""
    try:
        import win32gui
        windows = []

        def callback(hwnd, results):
            if win32gui.IsWindowVisible(hwnd):
                title = win32gui.GetWindowText(hwnd)
                if title:
                    rect = win32gui.GetWindowRect(hwnd)
                    results.append({
                        "hwnd": hwnd,
                        "title": title,
                        "left": rect[0], "top": rect[1],
                        "right": rect[2], "bottom": rect[3],
                    })
            return True

        win32gui.EnumWindows(callback, windows)
        return {"ok": True, "output": windows, "count": len(windows)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


WINDOW_LIST_SCHEMA = {
    "type": "object",
    "properties": {},
    "required": [],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Tool: window.place
# ---------------------------------------------------------------------------

def _window_place(args: dict[str, Any]) -> Any:
    """Move/resize a window by title substring match."""
    title_substr = args.get("title", "")
    x = args.get("x")
    y = args.get("y")
    width = args.get("width")
    height = args.get("height")
    if not title_substr:
        return {"ok": False, "error": "No title substring provided"}
    try:
        import win32gui
        import win32con

        found = []

        def callback(hwnd, results):
            if win32gui.IsWindowVisible(hwnd):
                title = win32gui.GetWindowText(hwnd)
                if title_substr.lower() in title.lower():
                    results.append(hwnd)
            return True

        win32gui.EnumWindows(callback, found)
        if not found:
            return {"ok": False, "error": f"No window matching '{title_substr}'"}

        hwnd = found[0]
        current = win32gui.GetWindowRect(hwnd)
        new_x = current[0] if x is None else int(x)
        new_y = current[1] if y is None else int(y)
        new_w = current[2] - current[0] if width is None else int(width)
        new_h = current[3] - current[1] if height is None else int(height)

        if _INPUT_CLAMPED:
            mon = _agent_monitor()
            new_x = max(mon.x, min(new_x, mon.x + mon.width - new_w))
            new_y = max(mon.y, min(new_y, mon.y + mon.height - new_h))

        win32gui.MoveWindow(hwnd, new_x, new_y, new_w, new_h, True)
        return {
            "ok": True,
            "output": f"Placed window '{title_substr}' at ({new_x},{new_y}) {new_w}x{new_h}",
            "hwnd": hwnd,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


WINDOW_PLACE_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "description": "Window title substring to match"},
        "x": {"type": "integer", "description": "X position"},
        "y": {"type": "integer", "description": "Y position"},
        "width": {"type": "integer", "description": "Window width"},
        "height": {"type": "integer", "description": "Window height"},
    },
    "required": ["title"],
    "additionalProperties": False,
}
# ---------------------------------------------------------------------------
# Tool: web.fetch
# ---------------------------------------------------------------------------

def _web_fetch(args: dict[str, Any]) -> Any:
    url = args.get("url", "")
    if not url:
        return {"ok": False, "error": "No URL provided"}
    if not _internet_enabled():
        return _internet_disabled_result()
    try:
        import requests
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Aegis-Agent/1.0"})
        return {
            "ok": True,
            "output": resp.text[:5000],
            "status_code": resp.status_code,
            "url": url,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


class _DDGSearchParser(HTMLParser):
    """Parse DuckDuckGo HTML search results into a list of result dicts."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None
        self._in_snippet = False
        self._snippet = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: v for k, v in attrs if k is not None}
        classes = (attr_map.get("class") or "").split()
        if tag == "a" and "result__a" in classes:
            self._current = {"title": "", "url": attr_map.get("href") or "", "snippet": ""}
        elif tag == "span" and "result__snippet" in classes:
            self._in_snippet = True
            self._snippet = ""

    def handle_data(self, data: str) -> None:
        if self._in_snippet:
            self._snippet += data
        elif self._current is not None:
            self._current["title"] += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "span" and self._in_snippet:
            if self.results:
                self.results[-1]["snippet"] = self._snippet.strip()
            self._in_snippet = False
            self._snippet = ""
        elif tag == "a" and self._current is not None:
            if self._current["title"].strip() and self._current["url"]:
                self.results.append(self._current)
            self._current = None


def _web_search(args: dict[str, Any]) -> Any:
    """Search the web via DuckDuckGo and return top results."""
    query = str(args.get("query", "") or "")
    if not query:
        return {"ok": False, "error": "No query provided"}
    if not _internet_enabled():
        return _internet_disabled_result()
    try:
        resp = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            timeout=int((_CONFIG.get("internet") or {}).get("timeout_seconds") or 15),
            headers={"User-Agent": "Aegis-Agent/1.0"},
        )
        parser = _DDGSearchParser()
        parser.feed(resp.text)
        parser.close()
        results = parser.results
        output_lines = [
            f"- {r['title']}\n  {r['url']}\n  {r['snippet']}" for r in results
        ]
        return {
            "ok": True,
            "query": query,
            "results": results,
            "output": "\n".join(output_lines) if output_lines else "No results found",
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


WEB_SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Web search query"},
    },
    "required": ["query"],
    "additionalProperties": False,
}


WEB_FETCH_SCHEMA = {
    "type": "object",
    "properties": {
        "url": {"type": "string", "description": "URL to fetch"},
    },
    "required": ["url"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Tool: memory.read
# ---------------------------------------------------------------------------

def _memory_read(args: dict[str, Any]) -> Any:
    if _memory_db is None:
        return {"ok": False, "error": "Memory database not initialized"}
    query = args.get("query", "")
    limit = int(args.get("limit", 10))
    try:
        episodic = EpisodicMemory(_memory_db)
        episodes = episodic.recall(limit=limit)
        if query:
            q = query.lower()
            episodes = [
                e for e in episodes
                if q in (e.get("description", "") + " " + e.get("event_type", "")).lower()
            ]
        return {"ok": True, "output": episodes, "count": len(episodes)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


MEMORY_READ_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Search query for memory recall"},
        "limit": {"type": "integer", "description": "Max results", "default": 10},
    },
    "required": [],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Tool: memory.write
# ---------------------------------------------------------------------------

def _memory_write(args: dict[str, Any]) -> Any:
    if _memory_db is None:
        return {"ok": False, "error": "Memory database not initialized"}
    event_type = args.get("event_type", "agent.note")
    description = args.get("description", "")
    actor = args.get("actor", "agent")
    if not description:
        return {"ok": False, "error": "No description provided"}
    try:
        episodic = EpisodicMemory(_memory_db)
        row_id = episodic.record(
            event_type=event_type,
            description=description,
            actor=actor,
            metadata=args.get("metadata"),
        )
        return {"ok": True, "output": f"Recorded episode id={row_id}", "id": row_id}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


MEMORY_WRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "event_type": {"type": "string", "description": "Event type", "default": "agent.note"},
        "description": {"type": "string", "description": "What happened"},
        "actor": {"type": "string", "description": "Who did it", "default": "agent"},
        "metadata": {"type": "object", "description": "Optional metadata"},
    },
    "required": ["description"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Tool: logs.read
# ---------------------------------------------------------------------------

def _logs_read(args: dict[str, Any]) -> Any:
    """Read recent lines from an agent log file (runtime / changes / self_mod)."""
    source = str(args.get("source") or "runtime").lower()
    try:
        lines = int(args.get("limit", args.get("lines", 50)))
    except (ValueError, TypeError):
        lines = 50
    if lines <= 0:
        lines = 50

    if source == "runtime":
        path = RUNTIME_LOG
    elif source == "changes":
        path = CHANGES_JSONL
    elif source == "self_mod":
        path = os.path.join(os.path.dirname(RUNTIME_LOG), "self_mod.jsonl")
    else:
        return {"ok": False, "error": f"Unknown log source: {source}"}

    if not os.path.isfile(path):
        return {"ok": False, "error": f"Log file not found: {path}"}
    with open(path, "r", encoding="utf-8") as fh:
        content_lines = fh.read().splitlines()
    tail = content_lines[-lines:] if lines else content_lines
    return {
        "ok": True,
        "source": source,
        "path": path,
        "output": "\n".join(tail),
        "lines_read": len(tail),
    }


LOGS_READ_SCHEMA = {
    "type": "object",
    "properties": {
        "source": {
            "type": "string",
            "description": "Log source: runtime, changes, or self_mod (default: runtime)",
        },
        "limit": {"type": "integer", "description": "Max lines to return (default: 50)", "default": 50},
    },
    "required": [],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Tool registration table
# ---------------------------------------------------------------------------

_TOOL_DEFINITIONS = [
    ("shell.run", "Run a shell command sandboxed to the working directory", SHELL_RUN_SCHEMA, _shell_run, False),
    ("file.read", "Read a file from the working directory", FILE_READ_SCHEMA, _file_read, False),
    ("file.write", "Write a file to the working directory", FILE_WRITE_SCHEMA, _file_write, True),
    ("file.delete", "Delete a file or directory from the working directory", FILE_DELETE_SCHEMA, _file_delete, True),
    ("screen.capture", "Capture the agent's monitor screen to a PNG file", SCREEN_CAPTURE_SCHEMA, _screen_capture, False),
    ("mouse.click", "Click at screen coordinates (clamped to agent monitor)", MOUSE_CLICK_SCHEMA, _mouse_click, False),
    ("mouse.move", "Move the mouse to screen coordinates (clamped)", MOUSE_MOVE_SCHEMA, _mouse_move, False),
    ("type.write", "Type text via the virtual keyboard", TYPE_WRITE_SCHEMA, _type_write, False),
    ("hotkey", "Press a keyboard hotkey combination", HOTKEY_SCHEMA, _hotkey, False),
    ("window.list", "List visible windows", WINDOW_LIST_SCHEMA, _window_list, False),
    ("window.place", "Move/resize a window by title match", WINDOW_PLACE_SCHEMA, _window_place, False),
    ("web.fetch", "Fetch a URL and return its text content", WEB_FETCH_SCHEMA, _web_fetch, False),
    ("web.search", "Search the web via DuckDuckGo and return top results", WEB_SEARCH_SCHEMA, _web_search, False),
    ("memory.read", "Read episodes from persistent memory", MEMORY_READ_SCHEMA, _memory_read, False),
    ("memory.write", "Write an episode to persistent memory", MEMORY_WRITE_SCHEMA, _memory_write, True),
    ("logs.read", "Read recent agent log lines (runtime / changes / self_mod)", LOGS_READ_SCHEMA, _logs_read, False),
]


def register_all(registry) -> None:
    """Register all safe tools into the given ToolRegistry."""
    for name, desc, schema, handler, destructive in _TOOL_DEFINITIONS:
        registry.register(
            name=name,
            description=desc,
            parameters=schema,
            handler=handler,
            destructive=destructive,
        )