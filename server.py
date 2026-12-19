"""Backwards-compatible root entrypoint for ``python server.py``."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from attention_visualizer.app import create_app  # noqa: E402
from attention_visualizer.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
else:
    app = create_app()
