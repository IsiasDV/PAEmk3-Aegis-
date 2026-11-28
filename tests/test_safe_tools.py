"""Tests for the safe tools — internet gating, web.search, web.fetch."""

from __future__ import annotations

import pytest

from tools import safe_tools


@pytest.fixture(autouse=True)
def _tools_env(monkeypatch, tmp_path):
    """Reset tool module state around every test."""
    monkeypatch.setattr(safe_tools, "_WORKING_DIR", str(tmp_path / "workspace"))
    safe_tools.setup(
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
    yield
    safe_tools.setup(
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


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text
        self.status_code = 200


def test_web_fetch_offline_blocked(monkeypatch):
    """web.fetch must refuse to run while internet access is disabled."""
    safe_tools.setup({"internet": {"enabled": False}})
    result = safe_tools._web_fetch({"url": "https://example.com"})
    assert result["ok"] is False
    assert "disabled" in result["error"]


def test_web_search_offline_blocked(monkeypatch):
    """web.search must refuse to run while internet access is disabled."""
    safe_tools.setup({"internet": {"enabled": False}})
    result = safe_tools._web_search({"query": "test query"})
    assert result["ok"] is False
    assert "disabled" in result["error"]


def test_web_search_requires_query():
    """web.search must reject an empty query."""
    result = safe_tools._web_search({"query": ""})
    assert result["ok"] is False
    assert "No query" in result["error"]


def test_web_search_parses_results(monkeypatch):
    """web.search parses DuckDuckGo-style HTML into structured results."""
    html = (
        "<html><body>"
        '<a class="result__a" href="https://example.com/page">Example Domain</a>'
        '<span class="result__snippet">An example page.</span>'
        '<a class="result__a" href="https://example.org/other">Another Example</a>'
        '<span class="result__snippet">Another example snippet.</span>'
        "</body></html>"
    )
    fake_resp = _FakeResponse(html)
    monkeypatch.setattr(safe_tools.requests, "get", lambda *a, **k: fake_resp)

    result = safe_tools._web_search({"query": "example"})
    assert result["ok"] is True
    assert result["query"] == "example"
    assert len(result["results"]) == 2
    assert result["results"][0]["title"] == "Example Domain"
    assert result["results"][0]["url"] == "https://example.com/page"
    assert result["results"][0]["snippet"] == "An example page."
    assert "Example Domain" in result["output"]
