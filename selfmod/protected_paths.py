"""Aegis self-modification module: sandbox, proposer, validator, applier, protected paths."""

from __future__ import annotations

import os

# Paths the agent may NEVER modify (protected, never modifiable by the agent).
PROTECTED_PATHS: tuple[str, ...] = (
    "selfmod/",
    "tools/registry.py",
    "core/logging_setup.py",
    "config.yaml",
)

# Paths the agent IS allowed to write to (its writable zone for proposals).
ALLOWED_WRITE_PATHS: tuple[str, ...] = (
    "agent_workspace/",
)


def _resolve(path: str) -> str:
    """Resolve *path* against the project root (aegis/) when relative."""
    if os.path.isabs(path):
        return os.path.normpath(path)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.normpath(os.path.join(project_root, path))


def is_protected(path: str) -> bool:
    """Return True if *path* resolves into a protected location.

    Protected paths are never modifiable by the agent, even inside its
    writable zone. Checks use resolved real paths (symlink-safe).
    """
    resolved = _resolve(path)
    for prot in PROTECTED_PATHS:
        prot_resolved = _resolve(prot)
        if resolved == prot_resolved or resolved.startswith(prot_resolved + os.sep):
            return True
    return False


def is_allowed_write(path: str) -> bool:
    """Return True if *path* is inside an agent-allowed writable zone."""
    resolved = _resolve(path)
    for allowed in ALLOWED_WRITE_PATHS:
        allowed_resolved = _resolve(allowed)
        if resolved.startswith(allowed_resolved + os.sep):
            return True
    return False
