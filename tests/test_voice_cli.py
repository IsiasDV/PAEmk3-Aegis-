"""Tests for the Mark 3 voice training CLI."""

from __future__ import annotations

import types
from pathlib import Path

from brain.voice_cli import build_voice_parser, run_voice_command


def _ns(command: str, **kwargs) -> types.SimpleNamespace:
    base = {"command": command}
    base.update(kwargs)
    return types.SimpleNamespace(**base)


def test_voice_cli_train_from_directory(tmp_path: Path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "a1.wav").write_bytes(b"audio-a1")
    out_dir = tmp_path / "models"
    args = _ns(
        "train",
        audio_dir=str(audio_dir),
        speaker_map='{"a1": "alice"}',
        epochs=1,
        lr=0.01,
        out=str(out_dir),
    )
    rc = run_voice_command(args)
    assert rc == 0
    assert (out_dir / "alice.npz").exists()


def test_voice_cli_status_returns_zero():
    args = _ns("status")
    assert run_voice_command(args) == 0


def test_voice_cli_enroll_returns_zero(tmp_path: Path):
    args = _ns("enroll", speaker_id="alice", audio_path=str(tmp_path / "a1.wav"))
    (tmp_path / "a1.wav").write_bytes(b"audio-a1")
    assert run_voice_command(args) == 0


def test_voice_cli_unknown_command_returns_usage_error():
    assert run_voice_command(_ns("bogus")) == 2
