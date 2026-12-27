"""Unit tests for Rocchio relevance feedback."""

from __future__ import annotations

import numpy as np
import pytest

from src.feedback import l2_normalize, rocchio_update


def test_rocchio_empty_feedback_returns_exact_q0():
    q0 = l2_normalize(np.array([0.6, -0.8, 0.0], dtype=np.float32))
    assert q0 is not None
    q_next = rocchio_update(q0, pos_vectors=None, neg_vectors=None)
    np.testing.assert_allclose(q_next, q0, atol=1e-7)

    q_next_empty = rocchio_update(q0, pos_vectors=[], neg_vectors=[])
    np.testing.assert_allclose(q_next_empty, q0, atol=1e-7)


def test_rocchio_positive_only_negative_only_and_mixed():
    q0 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    pos = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    neg = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)

    # Positive only: norm([1.0, 0.75, 0.0])
    q_pos = rocchio_update(q0, pos_vectors=pos, neg_vectors=None, alpha=1.0, beta=0.75, gamma=0.15)
    exp_pos = l2_normalize(np.array([1.0, 0.75, 0.0], dtype=np.float32))
    np.testing.assert_allclose(q_pos, exp_pos, atol=1e-6)

    # Negative only: norm([1.0, 0.0, -0.15]) -> preserves negative dimension!
    q_neg = rocchio_update(q0, pos_vectors=None, neg_vectors=neg, alpha=1.0, beta=0.75, gamma=0.15)
    exp_neg = l2_normalize(np.array([1.0, 0.0, -0.15], dtype=np.float32))
    np.testing.assert_allclose(q_neg, exp_neg, atol=1e-6)
    assert q_neg[2] < 0.0

    # Mixed: norm([1.0, 0.75, -0.15])
    q_mix = rocchio_update(q0, pos_vectors=pos, neg_vectors=neg, alpha=1.0, beta=0.75, gamma=0.15)
    exp_mix = l2_normalize(np.array([1.0, 0.75, -0.15], dtype=np.float32))
    np.testing.assert_allclose(q_mix, exp_mix, atol=1e-6)


def test_rocchio_degenerate_norm_falls_back_to_q0():
    q0 = np.array([1.0, 0.0], dtype=np.float32)
    # Choose alpha=1.0, gamma=1.0 with neg == q0 -> updated = [0, 0]
    q_next = rocchio_update(q0, pos_vectors=None, neg_vectors=[q0], alpha=1.0, beta=0.0, gamma=1.0)
    np.testing.assert_allclose(q_next, q0, atol=1e-7)


def test_rocchio_invalid_q0_raises():
    with pytest.raises(ValueError):
        rocchio_update(np.zeros(4, dtype=np.float32))
