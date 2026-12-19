"""Unit tests for DemoEngine and TransformersEngine invariants (no torch required)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from attention_visualizer.engine import DemoEngine, TransformersEngine


def test_demo_engine_validates_init_args() -> None:
    with pytest.raises(ValueError):
        DemoEngine(num_layers=0)
    with pytest.raises(ValueError):
        DemoEngine(num_heads=0)
    with pytest.raises(ValueError):
        DemoEngine(head_dim=2)
    with pytest.raises(ValueError):
        DemoEngine(max_tokens=0)


def test_demo_engine_caps_tokens_and_avoids_head_bias_saturation() -> None:
    engine = DemoEngine(max_tokens=16)
    long_text = " ".join(f"tok{i}" for i in range(40))
    res = engine.analyze(long_text, model_type="qwen", layer_idx=0)
    assert len(res["tokens"]) == 16

    # head 1 (head % 3 == 1) should not scale token-0 bias by seq_len
    last_row = res["attentions"][1][-1]
    assert math.isclose(sum(last_row), 1.0, rel_tol=1e-6)
    assert max(last_row[1:]) > 0.01


def test_transformers_engine_defaults_and_head_dim_resolution() -> None:
    engine = TransformersEngine()
    assert engine._trust_remote_code is False

    cfg_explicit = SimpleNamespace(hidden_size=1024, num_attention_heads=16, head_dim=128)
    assert TransformersEngine._resolve_head_dim(cfg_explicit, 1024, 16) == 128

    cfg_fallback = SimpleNamespace(hidden_size=896, num_attention_heads=14)
    assert TransformersEngine._resolve_head_dim(cfg_fallback, 896, 14) == 64


def test_transformers_engine_metadata_uses_explicit_head_dim() -> None:
    engine = TransformersEngine(model_id="test/model")
    engine._model = SimpleNamespace(
        config=SimpleNamespace(
            num_hidden_layers=28,
            num_attention_heads=16,
            hidden_size=1024,
            head_dim=128,
        )
    )
    meta = engine.metadata()
    assert meta.loaded is True
    assert meta.num_layers == 28
    assert meta.num_heads == 16
    assert meta.head_dim == 128
