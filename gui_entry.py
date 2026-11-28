"""PyInstaller entry point: launch the Mark 3 agent GUI directly."""

from __future__ import annotations

import sys
from pathlib import Path

from main import main


def _default_config_path() -> str:
    """Resolve the project config.yaml (next to the exe in frozen mode)."""
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if not (exe_dir / "config.yaml").exists():
            exe_dir = exe_dir.parent  # exe lives in <root>/dist, config at <root>
        return str(exe_dir / "config.yaml")
    return str(Path(__file__).resolve().parent / "config.yaml")


if __name__ == "__main__":
    sys.exit(main(["--gui", "--config", _default_config_path()]))
