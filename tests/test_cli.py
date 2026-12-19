"""Unit tests for the CLI argument parser."""

from __future__ import annotations

from attention_visualizer.cli import build_parser
from attention_visualizer.engine import DEFAULT_MODEL_ID


def test_cli_defaults() -> None:
    args = build_parser().parse_args([])
    assert args.host == "127.0.0.1"
    assert args.port == 8000
    assert args.model == DEFAULT_MODEL_ID
    assert args.demo is False


def test_cli_custom_flags() -> None:
    args = build_parser().parse_args(
        ["--host", "0.0.0.0", "--port", "9001", "--model", "Qwen/Qwen2.5-1.5B-Instruct", "--demo"]
    )
    assert args.host == "0.0.0.0"
    assert args.port == 9001
    assert args.model == "Qwen/Qwen2.5-1.5B-Instruct"
    assert args.demo is True
