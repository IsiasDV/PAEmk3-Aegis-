"""PyInstaller entry point: launch the Mark 3 agent GUI directly."""

from __future__ import annotations

import sys

from main import main


if __name__ == "__main__":
    sys.exit(main(["--gui"]))
