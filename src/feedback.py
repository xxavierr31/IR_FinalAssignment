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
