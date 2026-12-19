"""Scaled dot-product and custom Multihead Attention implementations."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


def _softmax_row(scores: Sequence[float]) -> list[float]:
    """Numerically stable softmax for a single attention score row."""
    if any(math.isnan(s) for s in scores):
        raise ValueError("scores must not contain NaN")
    pos_inf_count = sum(1 for s in scores if math.isinf(s) and s > 0)
    if pos_inf_count > 0:
        weight = 1.0 / pos_inf_count
        return [weight if math.isinf(s) and s > 0 else 0.0 for s in scores]
    finite_scores = [s for s in scores if math.isfinite(s)]
    if not finite_scores:
        return [0.0 for _ in scores]
    max_score = max(finite_scores)
    exps = [0.0 if math.isinf(s) and s < 0 else math.exp(s - max_score) for s in scores]
    denom = sum(exps)
    if denom == 0.0:
        return [0.0 for _ in scores]
    return [val / denom for val in exps]


def scaled_dot_product_attention(
    queries: Sequence[Sequence[float]],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    *,
    causal: bool = False,
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute pure-Python scaled dot-product attention for a single head.

    Args:
        queries: Sequence of shape ``(seq_len, head_dim)``.
        keys: Sequence of shape ``(seq_len, head_dim)``.
        values: Sequence of shape ``(seq_len, value_dim)``.
        causal: If True, masks positions ``k > q`` with ``-inf`` before softmax.

    Returns:
        Tuple ``(context, attention_weights)`` where ``attention_weights`` has
        shape ``(seq_len, seq_len)`` and each row sums to 1.0.
    """
    seq_len = len(queries)
    if seq_len == 0:
        raise ValueError("queries must be non-empty")
    if len(keys) != seq_len or len(values) != seq_len:
        raise ValueError("queries, keys, and values must have the same sequence length")

    head_dim = len(queries[0])
    if head_dim == 0:
        raise ValueError("head_dim must be positive")
    if any(len(q) != head_dim for q in queries) or any(len(k) != head_dim for k in keys):
        raise ValueError("All query and key vectors must share the same head_dim")

    value_dim = len(values[0])
    if value_dim == 0 or any(len(v) != value_dim for v in values):
        raise ValueError("All value vectors must share the same positive value_dim")

    scale = math.sqrt(head_dim)
    weights: list[list[float]] = []
    for q_idx in range(seq_len):
        q_vec = queries[q_idx]
        row_scores: list[float] = []
        for k_idx in range(seq_len):
            if causal and k_idx > q_idx:
                row_scores.append(float("-inf"))
            else:
                k_vec = keys[k_idx]
                dot = sum(a * b for a, b in zip(q_vec, k_vec, strict=True))
                row_scores.append(dot / scale)
        weights.append(_softmax_row(row_scores))

    context: list[list[float]] = []
    for q_idx in range(seq_len):
        row_weights = weights[q_idx]
        out_vec = [
            sum(row_weights[k_idx] * values[k_idx][d] for k_idx in range(seq_len))
            for d in range(value_dim)
        ]
        context.append(out_vec)

    return context, weights


def build_torch_mha(embed_dim: int, num_heads: int) -> Any:
    """Instantiate the PyTorch ``CustomMultiheadAttention`` module lazily."""
    if embed_dim <= 0 or num_heads <= 0:
        raise ValueError("embed_dim and num_heads must be positive integers")
    if embed_dim % num_heads != 0:
        raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")

    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for CustomMultiheadAttention. "
            'Install ML extras with: pip install "transformer-attention-visualizer[ml]"'
        ) from exc

    class CustomMultiheadAttention(nn.Module):
        """Modular PyTorch Multihead Self-Attention layer."""

        def __init__(self, d_model: int, n_heads: int) -> None:
            super().__init__()
            self.embed_dim = d_model
            self.num_heads = n_heads
            self.head_dim = d_model // n_heads
            self.query = nn.Linear(d_model, d_model)
            self.key = nn.Linear(d_model, d_model)
            self.value = nn.Linear(d_model, d_model)
            self.out = nn.Linear(d_model, d_model)

        def forward(
            self,
            x: torch.Tensor,
            mask: torch.Tensor | None = None,
            *,
            causal: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            batch_size, seq_len, embed_size = x.size()
            q = (
                self.query(x)
                .view(batch_size, seq_len, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )
            k = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = (
                self.value(x)
                .view(batch_size, seq_len, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )

            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

            if causal:
                causal_mask = torch.tril(
                    torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device)
                )
                scores = scores.masked_fill(~causal_mask, float("-inf"))

            if mask is not None:
                scores = scores.masked_fill(mask == 0, float("-inf"))

            attention_weights = torch.softmax(scores, dim=-1)
            attention_output = torch.matmul(attention_weights, v)
            attention_output = (
                attention_output.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_size)
            )
            output = self.out(attention_output)
            return output, attention_weights

    return CustomMultiheadAttention(embed_dim, num_heads)
