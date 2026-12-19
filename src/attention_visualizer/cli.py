"""Command-line entrypoint for the Transformer Attention Visualizer."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import uvicorn

from attention_visualizer.app import create_app
from attention_visualizer.engine import (
    DEFAULT_MODEL_ID,
    AttentionEngine,
    DemoEngine,
    TransformersEngine,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="attention-visualizer",
        description="Launch the Transformer Self-Attention Visualizer web dashboard.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind (default: 8000).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face causal LM model ID (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run with the zero-download deterministic CPU DemoEngine.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI flags and start the Uvicorn server."""
    parser = build_parser()
    args = parser.parse_args(argv)

    engine: AttentionEngine = DemoEngine() if args.demo else TransformersEngine(model_id=args.model)
    app = create_app(engine=engine)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
