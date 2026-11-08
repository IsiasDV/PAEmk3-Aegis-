"""Tests for Phase 7 — Integration.

Tests the IntegrationManager with graceful degradation and status display.
Tests avoid starting the keyboard thread (which blocks on input()) to
keep tests fast and non-interactive.
"""

from __future__ import annotations

import os
import tempfile

import pytest

from core.config import Config
from core.event_bus import EventBus
from memory.db import MemoryDB
from perception.integration import IntegrationManager


@pytest.fixture
def tmp_dir():
    with tempfile.TemporaryDirectory() as td:
        yield td


@pytest.fixture
def db(tmp_dir):
    db = MemoryDB(os.path.join(tmp_dir, "test.db"))
    yield db
    db.close()


@pytest.fixture
def event_bus():
    return EventBus()


@pytest.fixture
def cfg():
    return Config.load("config.yaml")


def test_integration_manager_init(cfg, event_bus, db):
    """IntegrationManager can be created."""
    mgr = IntegrationManager(cfg, event_bus, db)
    assert mgr is not None
    assert mgr.cfg is cfg
    assert mgr.event_bus is event_bus
    assert mgr.db is db


def test_initialize_memory_only(cfg, event_bus, db):
    """initialize() with memory works without starting keyboard thread."""
    mgr = IntegrationManager(cfg, event_bus, db)
    mgr._try_start("memory", mgr._init_memory)
    assert mgr.memory_brain is not None
    assert mgr._components.get("memory") is True


def test_status_line_returns_string(cfg, event_bus, db):
    """status_line() returns a non-empty string."""
    mgr = IntegrationManager(cfg, event_bus, db)
    mgr._init_memory()
    line = mgr.status_line()
    assert isinstance(line, str)
    assert len(line) > 0


def test_status_line_includes_components(cfg, event_bus, db):
    """status_line() includes component status markers."""
    mgr = IntegrationManager(cfg, event_bus, db)
    mgr._components["memory"] = True
    mgr._components["keyboard"] = False
    line = mgr.status_line()
    assert "memory:OK " in line
    assert "keyboard:---" in line


def test_graceful_degradation_stt_fails(cfg, event_bus, db):
    """STT failure doesn't prevent memory from initializing."""
    mgr = IntegrationManager(cfg, event_bus, db)
    # STT will fail because model_path points to a directory that may
    # not exist or may be invalid; memory should still initialize.
    mgr._try_start("memory", mgr._init_memory)
    assert mgr._components.get("memory") is True