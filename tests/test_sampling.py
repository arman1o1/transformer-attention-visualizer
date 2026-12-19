"""Unit tests for temperature, Top-K, Top-P sampling filters and candidate selection."""

from __future__ import annotations

import math

import pytest

from attention_visualizer.sampling import apply_sampling_filters, select_top_candidates


def test_temperature_scales_distribution_sharpness() -> None:
    logits = [3.0, 2.0, 1.0, 0.0]
    sharp = apply_sampling_filters(logits, temperature=0.3, top_k=0, top_p=1.0)
    flat = apply_sampling_filters(logits, temperature=2.0, top_k=0, top_p=1.0)

    assert math.isclose(sum(sharp), 1.0, rel_tol=1e-6)
    assert math.isclose(sum(flat), 1.0, rel_tol=1e-6)
    assert sharp[0] > flat[0]
    assert flat[-1] > sharp[-1]


def test_top_k_filters_tail_tokens() -> None:
    logits = [5.0, 4.0, 3.0, 2.0, 1.0]
    probs = apply_sampling_filters(logits, temperature=1.0, top_k=2, top_p=1.0)

    assert math.isclose(sum(probs), 1.0, rel_tol=1e-6)
    assert probs[0] > 0.0 and probs[1] > 0.0
    assert probs[2] == 0.0 and probs[3] == 0.0 and probs[4] == 0.0


def test_top_p_nucleus_keeps_minimum_prefix() -> None:
    logits = [4.0, 1.0, 0.5, -2.0]
    probs = apply_sampling_filters(logits, temperature=1.0, top_k=0, top_p=0.5)

    # First token already exceeds 0.5 probability, so only token 0 should remain
    assert math.isclose(probs[0], 1.0, rel_tol=1e-6)
    assert all(p == 0.0 for p in probs[1:])


def test_select_top_candidates_handles_small_vocab() -> None:
    vocab = ["alpha", "beta", "gamma"]
    probs = [0.2, 0.7, 0.1]
    candidates = select_top_candidates(probs, lambda i: vocab[i], top_n=5)

    assert len(candidates) == 3
    assert [c["token"] for c in candidates] == ["beta", "alpha", "gamma"]
    assert math.isclose(candidates[0]["prob"], 0.7)


@pytest.mark.parametrize(
    ("logits", "kwargs"),
    [
        ([], {}),
        ([1.0, 2.0], {"temperature": 0.0}),
        ([1.0, 2.0], {"temperature": -1.0}),
        ([1.0, 2.0], {"top_k": -1}),
        ([1.0, 2.0], {"top_p": 0.0}),
        ([1.0, 2.0], {"top_p": 1.5}),
        ([1.0, 2.0], {"temperature": float("nan")}),
        ([1.0, float("nan")], {}),
    ],
)
def test_apply_sampling_filters_validates_inputs(
    logits: list[float],
    kwargs: dict[str, float | int],
) -> None:
    with pytest.raises(ValueError):
        apply_sampling_filters(logits, **kwargs)  # type: ignore[arg-type]


def test_apply_sampling_filters_handles_pos_inf_and_subnormal_temp() -> None:
    probs = apply_sampling_filters([1.0, float("inf"), float("inf")], top_k=0, top_p=1.0)
    assert probs == [0.0, 0.5, 0.5]

    overflow = apply_sampling_filters([1.0, 1.0], temperature=1e-309, top_k=0, top_p=1.0)
    assert overflow == [0.5, 0.5]
