"""Rocchio relevance feedback and vector normalization utilities."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from config import RETRIEVAL_CONFIG


def l2_normalize(
    vec: np.ndarray,
    eps: float = RETRIEVAL_CONFIG.norm_eps,
) -> np.ndarray | None:
    """Return L2-normalized float32 copy of a 1D vector, or None if degenerate."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr.astype(np.float64)))
    if not np.isfinite(norm) or norm <= eps:
        return None
    return (arr / norm).astype(np.float32)


def calibrate_modality_scale(
    q0: np.ndarray,
    feedback_vectors: np.ndarray | Sequence[np.ndarray],
    gallery_embeddings: np.ndarray,
    percentile: float = 99.5,
    eps: float = RETRIEVAL_CONFIG.norm_eps,
) -> float:
    """Compute a damping scale in (0, 1] aligning image-feedback score spread to q0.

    In dual-encoder spaces like MMRet-large / CLIP, image-to-image cosine
    similarities have a much wider upper tail than text-to-image similarities
    (the cross-modal gap). Comparing the upper-tail spread (p99.5 - median) of
    the feedback centroid against q0 over the gallery ensures that:
    - Image-only queries (same modality) keep scale == 1.0.
    - Text and composed queries damp beta/gamma proportionally so visual
      feedback refines rankings without overwhelming the original query q0.
    """
    q0_norm = l2_normalize(q0, eps=eps)
    if q0_norm is None:
        return 1.0

    fb_arr = np.asarray(feedback_vectors, dtype=np.float64)
    if fb_arr.size == 0:
        return 1.0
    if fb_arr.ndim == 1:
        fb_arr = fb_arr[None, :]
    centroid = np.mean(fb_arr, axis=0).astype(np.float32)

    emb = np.asarray(gallery_embeddings, dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] < 2 or emb.shape[1] != q0_norm.shape[0]:
        return 1.0

    q0_scores = emb @ q0_norm
    fb_scores = emb @ centroid

    q0_spread = float(np.percentile(q0_scores, percentile) - np.median(q0_scores))
    fb_spread = float(np.percentile(fb_scores, percentile) - np.median(fb_scores))

    if (
        not np.isfinite(q0_spread)
        or not np.isfinite(fb_spread)
        or q0_spread <= eps
        or fb_spread <= eps
    ):
        return 1.0

    return float(min(1.0, q0_spread / fb_spread))


def rocchio_update(
    q0: np.ndarray,
    pos_vectors: np.ndarray | Sequence[np.ndarray] | None = None,
    neg_vectors: np.ndarray | Sequence[np.ndarray] | None = None,
    alpha: float = RETRIEVAL_CONFIG.rocchio_alpha,
    beta: float = RETRIEVAL_CONFIG.rocchio_beta,
    gamma: float = RETRIEVAL_CONFIG.rocchio_gamma,
    eps: float = RETRIEVAL_CONFIG.norm_eps,
) -> np.ndarray:
    """Compute a normalized Rocchio query update anchored on the original q0.

    Formula:
        q_next = norm(alpha * q0 + beta * mean(pos) - gamma * mean(neg))

    Properties enforced:
    - Anchored strictly on normalized q0 (never drifts when feedback is empty).
    - Skips empty positive or negative centroid terms.
    - Does NOT clip negative embedding dimensions.
    - Falls back to normalized q0 if the updated vector norm is degenerate.
    """
    q0_norm = l2_normalize(q0, eps=eps)
    if q0_norm is None:
        raise ValueError("Original query vector q0 is empty, non-finite, or zero-norm.")

    has_pos = pos_vectors is not None and len(pos_vectors) > 0
    has_neg = neg_vectors is not None and len(neg_vectors) > 0

    if not has_pos and not has_neg:
        return q0_norm.copy()

    updated = float(alpha) * q0_norm.astype(np.float64)

    if has_pos:
        pos_arr = np.asarray(pos_vectors, dtype=np.float64)
        if pos_arr.ndim == 1:
            pos_arr = pos_arr[None, :]
        if pos_arr.shape[1] != q0_norm.shape[0]:
            raise ValueError(
                f"Positive vector dim {pos_arr.shape[1]} != query dim {q0_norm.shape[0]}"
            )
        updated = updated + float(beta) * np.mean(pos_arr, axis=0)

    if has_neg:
        neg_arr = np.asarray(neg_vectors, dtype=np.float64)
        if neg_arr.ndim == 1:
            neg_arr = neg_arr[None, :]
        if neg_arr.shape[1] != q0_norm.shape[0]:
            raise ValueError(
                f"Negative vector dim {neg_arr.shape[1]} != query dim {q0_norm.shape[0]}"
            )
        updated = updated - float(gamma) * np.mean(neg_arr, axis=0)

    normalized = l2_normalize(updated, eps=eps)
    if normalized is None:
        return q0_norm.copy()
    return normalized
