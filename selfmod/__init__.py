"""Aegis self-modification module: sandbox, proposer, validator, applier, protected paths."""

from selfmod.protected_paths import ALLOWED_WRITE_PATHS, PROTECTED_PATHS, is_allowed_write, is_protected

__all__ = [
    "PROTECTED_PATHS",
    "ALLOWED_WRITE_PATHS",
    "is_protected",
    "is_allowed_write",
]
