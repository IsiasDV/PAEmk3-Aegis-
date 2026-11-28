"""Command-line interface for the Mark 3 voice training subsystem."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from brain.voice_runtime import VoiceRuntime


def build_voice_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aegis-voice", description="Mark 3 voice training commands")
    sub = parser.add_subparsers(dest="command")

    train = sub.add_parser("train", help="Train speakers from an audio directory")
    train.add_argument("--audio-dir", required=True, help="Directory of .wav files")
    train.add_argument("--speaker-map", default=None, help="JSON mapping filename-stem -> speaker id")
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--lr", type=float, default=0.01)
    train.add_argument("--out", default=None, help="Output directory for trained speaker models")

    status = sub.add_parser("status", help="Show voice subsystem status")
    status.set_defaults(func=lambda args: _cmd_status(args))

    enroll = sub.add_parser("enroll", help="Enroll a speaker from a single audio file")
    enroll.add_argument("speaker_id")
    enroll.add_argument("audio_path")
    enroll.set_defaults(func=lambda args: _cmd_enroll(args))

    identify = sub.add_parser("identify", help="Identify the speaker of an audio file")
    identify.add_argument("audio_path")
    identify.set_defaults(func=lambda args: _cmd_identify(args))

    return parser


def _cmd_train(args) -> int:
    runtime = VoiceRuntime.from_config({}, dim=64)
    speaker_map = json.loads(args.speaker_map) if args.speaker_map else None
    runtime.train_from_directory(
        audio_dir=args.audio_dir,
        speaker_map=speaker_map,
        epochs=args.epochs,
        lr=args.lr,
    )
    speakers = runtime.status()["speakers"]
    out_dir = Path(args.out) if args.out else Path("voice_models")
    out_dir.mkdir(parents=True, exist_ok=True)
    for speaker_id in speakers:
        runtime.pipeline.save(out_dir / f"{speaker_id}.npz")
    print(f"[voice] trained speakers: {speakers}")
    return 0


def _cmd_status(args) -> int:
    runtime = VoiceRuntime.from_config({}, dim=64)
    status = runtime.status()
    status["models_dir"] = str(Path("voice_models"))
    print(f"[voice] status: {status}")
    return 0


def _cmd_enroll(args) -> int:
    runtime = VoiceRuntime.from_config({}, dim=64)
    audio = Path(args.audio_path).read_bytes()
    runtime.enroll(speaker_id=args.speaker_id, audio=audio)
    print(f"[voice] enrolled speaker: {args.speaker_id}")
    return 0


def _cmd_identify(args) -> int:
    runtime = VoiceRuntime.from_config({}, dim=64)
    audio = Path(args.audio_path).read_bytes()
    speaker_id = runtime.identify(audio=audio)
    print(f"[voice] identified speaker: {speaker_id}")
    return 0


def run_voice_command(args) -> int:
    """Dispatch voice CLI subcommands."""
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "status":
        return _cmd_status(args)
    if args.command == "enroll":
        return _cmd_enroll(args)
    if args.command == "identify":
        return _cmd_identify(args)
    print("[voice] usage: aegis-voice {train,status,enroll,identify} ...")
    return 2
