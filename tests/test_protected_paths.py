"""Tests for the Phase 8 self-modification protected paths."""

from __future__ import annotations

import os

from selfmod.protected_paths import (
    ALLOWED_WRITE_PATHS,
    PROTECTED_PATHS,
    is_allowed_write,
    is_protected,
)


def test_protected_paths_contain_core_modules():
    assert "tools/registry.py" in PROTECTED_PATHS
    assert "core/logging_setup.py" in PROTECTED_PATHS
    assert "selfmod/" in PROTECTED_PATHS
    assert "config.yaml" in PROTECTED_PATHS


def test_agent_workspace_is_allowed_write_but_not_protected():
    assert is_allowed_write("agent_workspace/some_new_feature.py") is True
    assert is_protected("agent_workspace/some_new_feature.py") is False


def test_core_source_is_protected():
    assert is_protected("tools/registry.py") is True
    assert is_protected("core/logging_setup.py") is True
    assert is_protected("selfmod/anything.py") is True


def test_config_is_protected():
    assert is_protected("config.yaml") is True


def test_paths_outside_project_are_not_protected():
    assert is_protected(os.path.abspath(os.sep) + "etc" + os.sep + "passwd") is False


def test_agent_cannot_write_to_protected_paths():
    for protected in PROTECTED_PATHS:
        assert is_allowed_write(protected) is False, f"{protected} must not be agent-writable"


def test_protected_paths_are_immutable_check():
    # A path nested under a protected directory is protected.
    assert is_protected("tools/registry.py") is True
    assert is_protected("tools/other.py") is False


def test_allowed_write_paths_are_within_agent_workspace():
    for allowed in ALLOWED_WRITE_PATHS:
        assert allowed.startswith("agent_workspace")
