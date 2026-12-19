"""Unit tests for scaled dot-product and custom Multihead Attention."""

from __future__ import annotations

import math

import pytest

from attention_visualizer.attention import build_torch_mha, scaled_dot_product_attention


def test_sdpa_shapes_and_row_normalization() -> None:
    queries = [[1.0, 0.0, 0.5, -0.5], [0.0, 1.0, -0.5, 0.5], [0.5, 0.5, 0.5, 0.5]]
    keys = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]
    values = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]

    context, weights = scaled_dot_product_attention(queries, keys, values, causal=False)

    assert len(context) == 3
    assert all(len(row) == 2 for row in context)
    assert len(weights) == 3
    assert all(len(row) == 3 for row in weights)
    for row in weights:
        assert math.isclose(sum(row), 1.0, rel_tol=1e-6)
        assert all(w >= 0.0 for w in row)


def test_sdpa_causal_mask_zeroes_future_positions() -> None:
    queries = [[0.2, 0.8], [0.5, 0.5], [0.9, 0.1], [0.1, 0.9]]
    keys = [[0.3, 0.7], [0.6, 0.4], [0.8, 0.2], [0.4, 0.6]]
    values = [[1.0], [2.0], [3.0], [4.0]]

    _, weights = scaled_dot_product_attention(queries, keys, values, causal=True)

    for q_idx in range(len(queries)):
        assert math.isclose(sum(weights[q_idx]), 1.0, rel_tol=1e-6)
        for k_idx in range(q_idx + 1, len(keys)):
            assert weights[q_idx][k_idx] == 0.0


@pytest.mark.parametrize(
    ("queries", "keys", "values"),
    [
        ([], [], []),
        ([[1.0]], [[1.0], [2.0]], [[1.0]]),
        ([[1.0, 2.0]], [[1.0]], [[1.0]]),
        ([[1.0]], [[1.0]], [[]]),
    ],
)
def test_sdpa_rejects_invalid_shapes(
    queries: list[list[float]],
    keys: list[list[float]],
    values: list[list[float]],
) -> None:
    with pytest.raises(ValueError):
        scaled_dot_product_attention(queries, keys, values)


@pytest.mark.parametrize(
    ("embed_dim", "num_heads"),
    [
        (0, 4),
        (16, 0),
        (15, 4),
    ],
)
def test_build_torch_mha_validates_dimensions(embed_dim: int, num_heads: int) -> None:
    with pytest.raises(ValueError):
        build_torch_mha(embed_dim, num_heads)


def test_sdpa_softmax_row_handles_nan_and_pos_inf() -> None:
    from attention_visualizer.attention import _softmax_row

    with pytest.raises(ValueError, match="NaN"):
        _softmax_row([1.0, float("nan")])

    weights = _softmax_row([1.0, float("inf"), float("inf"), float("-inf")])
    assert weights == [0.0, 0.5, 0.5, 0.0]


def test_torch_custom_mha_forward_when_torch_installed() -> None:
    torch = pytest.importorskip("torch")
    mha = build_torch_mha(embed_dim=16, num_heads=4)
    x = torch.randn(1, 5, 16)
    output, weights = mha(x, causal=True)

    assert tuple(output.shape) == (1, 5, 16)
    assert tuple(weights.shape) == (1, 4, 5, 5)
    row_sums = weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)
    upper = torch.triu(weights[0, 0], diagonal=1)
    assert torch.allclose(upper, torch.zeros_like(upper))
