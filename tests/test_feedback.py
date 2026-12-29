"""Unit tests for Rocchio relevance feedback."""

from __future__ import annotations

import numpy as np
import pytest

from src.feedback import calibrate_modality_scale, l2_normalize, rocchio_update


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


def test_calibrate_modality_scale_damps_cross_modal_gap_and_preserves_same_modality():
    rng = np.random.default_rng(7)
    # Construct synthetic image cone in first 32 dims + orthogonal text subspace
    n, d = 400, 64
    img_vecs = np.zeros((n, d), dtype=np.float32)
    img_vecs[:, :32] = rng.normal(size=(n, 32)).astype(np.float32)
    # Plant a tight visual cluster so image-image p99.5 is high (~0.95)
    cluster_dir = l2_normalize(rng.normal(size=32).astype(np.float32))
    assert cluster_dir is not None
    img_vecs[:10, :32] = cluster_dir + 0.08 * rng.normal(size=(10, 32)).astype(np.float32)
    img_vecs /= np.linalg.norm(img_vecs, axis=1, keepdims=True)

    # Text query has ~0.25 alignment with the visual cluster (simulating CLIP/MMRet modality gap)
    q_text = np.zeros(d, dtype=np.float32)
    q_text[:32] = 0.25 * cluster_dir
    orth = l2_normalize(rng.normal(size=32).astype(np.float32))
    assert orth is not None
    q_text[32:] = float(np.sqrt(1.0 - 0.25**2)) * orth
    q_text = l2_normalize(q_text)
    assert q_text is not None

    scale_text = calibrate_modality_scale(q_text, img_vecs[:2], img_vecs)
    assert 0.10 < scale_text < 0.40

    # Same-modality image query should stay near 1.0 (never amplified > 1.0)
    scale_img = calibrate_modality_scale(img_vecs[0], img_vecs[1:3], img_vecs)
    assert 0.85 <= scale_img <= 1.0
