"""Pure sampling filters (Temperature, Top-K, Top-P) and candidate extraction."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any


def _softmax(values: Sequence[float]) -> list[float]:
    if any(math.isnan(v) for v in values):
        raise ValueError("logits must not contain NaN")
    pos_inf_count = sum(1 for v in values if math.isinf(v) and v > 0)
    if pos_inf_count > 0:
        weight = 1.0 / pos_inf_count
        return [weight if math.isinf(v) and v > 0 else 0.0 for v in values]
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return [0.0 for _ in values]
    peak = max(finite)
    exps = [0.0 if math.isinf(v) and v < 0 else math.exp(v - peak) for v in values]
    total = sum(exps)
    if total == 0.0:
        return [0.0 for _ in values]
    return [e / total for e in exps]


def apply_sampling_filters(
    logits: Sequence[float],
    *,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
) -> list[float]:
    """Apply temperature scaling, Top-K, and Top-P (nucleus) filtering to logits.

    Args:
        logits: Unnormalized next-token logits.
        temperature: Positive temperature divisor.
        top_k: Number of highest-logit tokens to retain (``0`` disables Top-K).
        top_p: Cumulative probability threshold in ``(0, 1]`` (``1.0`` disables Top-P).

    Returns:
        Normalized probability distribution of the same length as ``logits``.
    """
    if not logits:
        raise ValueError("logits must be non-empty")
    if any(math.isnan(x) for x in logits):
        raise ValueError("logits must not contain NaN")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0.0, 1.0]")

    scaled = [float(x) / temperature for x in logits]

    if 0 < top_k < len(scaled):
        threshold = sorted(scaled, reverse=True)[top_k - 1]
        scaled = [x if x >= threshold else float("-inf") for x in scaled]

    if top_p < 1.0:
        order = sorted(range(len(scaled)), key=lambda i: scaled[i], reverse=True)
        sorted_logits = [scaled[i] for i in order]
        sorted_probs = _softmax(sorted_logits)

        cumulative = 0.0
        keep_flags = [False] * len(order)
        for pos, prob in enumerate(sorted_probs):
            if pos == 0:
                keep_flags[pos] = True
            else:
                # Keep token if cumulative probability before it has not exceeded top_p
                keep_flags[pos] = cumulative <= top_p
            cumulative += prob

        filtered = [float("-inf")] * len(scaled)
        for pos, idx in enumerate(order):
            if keep_flags[pos]:
                filtered[idx] = scaled[idx]
        scaled = filtered

    return _softmax(scaled)


def select_top_candidates(
    probs: Sequence[float],
    decode_token: Callable[[int], str],
    *,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Return the top-N decoded token candidates with probabilities."""
    if top_n <= 0:
        raise ValueError("top_n must be positive")
    count = min(top_n, len(probs))
    top_indices = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:count]
    return [{"token": decode_token(idx), "prob": float(probs[idx])} for idx in top_indices]
