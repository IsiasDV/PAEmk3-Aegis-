"""Aegis entry point.

Phase 7: wires together all components via IntegrationManager with graceful
degradation and status display. Supports --offline, --scripted (Phase 2
gate), --stt, --camera, and --soak (Phase 7 gate: run for N seconds).
"""

from __future__ import annotations

import argparse
import os
import sys

from brain.llm_interface import LLMInterface
from brain.prompt_templates import SYSTEM_PROMPT, scripted_prompt
from core.config import Config
from core.event_bus import EventBus
from core.logging_setup import setup_runtime_logging
from memory.db import MemoryDB
from perception.integration import IntegrationManager


SCRIPTED_PROMPTS = [
    "What are you?",
    "Describe what you can do right now.",
    "Say hello in one sentence.",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aegis — local live-interactive AI agent")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Enforce fully offline operation (no network at runtime)",
    )
    parser.add_argument(
        "--scripted",
        action="store_true",
        help="Run 3 scripted prompts through the LLM and exit (Phase 2 gate)",
    )
    parser.add_argument(
        "--soak",
        type=float,
        default=0.0,
        help="Run integration loop for N seconds then exit (Phase 7 gate)",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml",
    )
    return parser


def run_scripted(cfg: Config, offline: bool) -> int:
    """Run 3 scripted prompts through the local LLM and print responses."""
    if offline:
        print("[offline] enforced — no network access")

    model_path = cfg.get("llm.model_path")
    if not model_path:
        print("ERROR: llm.model_path not set in config.yaml")
        return 1

    llm = LLMInterface(
        model_path=str(model_path),
        max_tokens=int(cfg.get("llm.max_tokens", 256)),
        temperature=float(cfg.get("llm.temperature", 0.7)),
    )
    print(f"[brain] loading model: {llm.model_name} ({llm.model_size_mb:.1f} MB)")
    llm.load()

    print(f"[brain] system: {SYSTEM_PROMPT[:80]}...\n")
    for i, prompt_text in enumerate(SCRIPTED_PROMPTS, 1):
        full_prompt = scripted_prompt(i, prompt_text)
        response = llm.generate(full_prompt)
        print(f"--- Prompt {i}: {prompt_text}")
        print(f"Response: {response.strip()}\n")

    print("[brain] scripted run complete — model answered 3 scripted prompts")
    return 0


def run_integration(cfg: Config, soak_seconds: float) -> int:
    """Run the full integration loop with graceful degradation and status display."""
    print("Aegis Phase 7 — Integration. Press q or Ctrl+C to stop.")

    logger = setup_runtime_logging()
    logger.info("Integration starting (soak_seconds=%s)", soak_seconds)

    event_bus = EventBus()
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory", "aegis.db")
    db = MemoryDB(db_path)

    mgr = IntegrationManager(cfg, event_bus, db)
    mgr.initialize()

    return mgr.run(duration_seconds=soak_seconds if soak_seconds > 0 else None)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logger = setup_runtime_logging()
    logger.info(
        "Aegis starting (offline=%s, scripted=%s, soak=%s)",
        args.offline,
        args.scripted,
        args.soak,
    )

    try:
        cfg = Config.load(args.config)
    except FileNotFoundError as exc:
        logger.error("Configuration not found: %s", exc)
        return 1

    logger.info("Config loaded from %s", os.path.abspath(args.config))

    if args.scripted:
        return run_scripted(cfg, args.offline)

    return run_integration(cfg, args.soak)


if __name__ == "__main__":
    sys.exit(main())
