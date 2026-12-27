"""Unit tests for multimodal query fusion, FAISS search, and MMR exploration."""

from __future__ import annotations

import numpy as np
import pytest

from src.retrieval import (
    GalleryIndex,
    SearchResult,
    build_faiss_index,
    compute_gallery_signature,
    fuse_query,
    select_mmr_exploration,
)


def test_fuse_query_single_modality_ignores_lambda():
    t = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    i = np.array([0.0, 5.0, 12.0], dtype=np.float32)

    t0 = fuse_query(text_vec=t, lam=0.0)
    t1 = fuse_query(text_vec=t, lam=0.5)
    t2 = fuse_query(text_vec=t, lam=1.0)
    expected_t = np.array([0.6, 0.8, 0.0], dtype=np.float32)
    np.testing.assert_allclose(t0, expected_t, atol=1e-6)
    np.testing.assert_allclose(t1, expected_t, atol=1e-6)
    np.testing.assert_allclose(t2, expected_t, atol=1e-6)

    i0 = fuse_query(image_vec=i, lam=0.0)
    i1 = fuse_query(image_vec=i, lam=1.0)
    expected_i = np.array([0.0, 5.0 / 13.0, 12.0 / 13.0], dtype=np.float32)
    np.testing.assert_allclose(i0, expected_i, atol=1e-6)
    np.testing.assert_allclose(i1, expected_i, atol=1e-6)


def test_fuse_query_lambda_endpoints_match_single_modality():
    t = np.array([1.0, 2.0, -3.0], dtype=np.float32)
    i = np.array([-2.0, 0.5, 1.5], dtype=np.float32)

    q_img_only = fuse_query(image_vec=i)
    q_txt_only = fuse_query(text_vec=t)
    q_lam0 = fuse_query(text_vec=t, image_vec=i, lam=0.0)
    q_lam1 = fuse_query(text_vec=t, image_vec=i, lam=1.0)

    np.testing.assert_allclose(q_lam0, q_img_only, atol=1e-6)
    np.testing.assert_allclose(q_lam1, q_txt_only, atol=1e-6)


def test_fuse_query_preserves_raw_norms_by_default_and_supports_independent_norm():
    # Default preserve_raw_norms=True matches MMRet-large native fusion at lam=0.5:
    # norm(0.5 * i_raw + 0.5 * t_raw) == norm(i_raw + t_raw)
    t = np.array([10.0, 0.0], dtype=np.float32)
    i = np.array([0.0, 1.0], dtype=np.float32)

    q_native = fuse_query(text_vec=t, image_vec=i, lam=0.5)
    expected_native = np.array([10.0, 1.0], dtype=np.float64)
    expected_native = (expected_native / np.linalg.norm(expected_native)).astype(np.float32)
    np.testing.assert_allclose(q_native, expected_native, atol=1e-6)

    # Lower lam shifts back toward image; higher lam shifts further toward text
    q_keep = fuse_query(text_vec=t, image_vec=i, lam=0.1)
    q_push = fuse_query(text_vec=t, image_vec=i, lam=0.8)
    assert q_keep[1] > q_native[1] > q_push[1]
    assert q_keep[0] < q_native[0] < q_push[0]

    # Opting out via preserve_raw_norms=False cancels raw scale differences
    q_unit = fuse_query(text_vec=t, image_vec=i, lam=0.5, preserve_raw_norms=False)
    expected_unit = np.array([1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)], dtype=np.float32)
    np.testing.assert_allclose(q_unit, expected_unit, atol=1e-6)


def test_fuse_query_invalid_and_degenerate_inputs():
    with pytest.raises(ValueError):
        fuse_query(text_vec=None, image_vec=None)

    with pytest.raises(ValueError):
        fuse_query(text_vec=np.zeros(4, dtype=np.float32))

    with pytest.raises(ValueError):
        fuse_query(text_vec=np.array([1.0, 0.0]), image_vec=np.array([0.0, 1.0]), lam=1.5)

    # Opposite vectors at lam=0.5 cancel out; must fall back cleanly to finite unit vector
    q = fuse_query(
        text_vec=np.array([1.0, 0.0], dtype=np.float32),
        image_vec=np.array([-1.0, 0.0], dtype=np.float32),
        lam=0.5,
    )
    assert np.all(np.isfinite(q))
    assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-6


def test_mmr_exploration_promotes_diversity_and_is_deterministic():
    # Query is [1, 0, 0]
    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    # Two near-duplicate high-sim vectors (rows 0, 1) and one slightly less relevant orthogonal-ish vector (row 2)
    vecs = np.array(
        [
            [0.95, 0.3122499, 0.0],   # row 0: cos(q) = 0.95
            [0.94, 0.3411744, 0.0],   # row 1: cos(q) = 0.94, very similar to row 0 (~0.999)
            [0.85, -0.5267827, 0.0],  # row 2: cos(q) = 0.85, lower sim to row 0 (~0.643)
        ],
        dtype=np.float32,
    )
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    candidates = [
        SearchResult(row_idx=0, image_id="img0", score=float(vecs[0] @ q), rel_path="val2017/img0.jpg"),
        SearchResult(row_idx=1, image_id="img1", score=float(vecs[1] @ q), rel_path="val2017/img1.jpg"),
        SearchResult(row_idx=2, image_id="img2", score=float(vecs[2] @ q), rel_path="val2017/img2.jpg"),
    ]

    picked = select_mmr_exploration(q, candidates, vecs, k=2, eta=0.7)
    assert [r.image_id for r in picked] == ["img0", "img2"]

    # Exhaustion returns fewer items gracefully
    picked_all = select_mmr_exploration(q, candidates, vecs, k=10, eta=0.7)
    assert len(picked_all) == 3

    # Empty pool returns []
    assert select_mmr_exploration(q, [], vecs, k=6, eta=0.7) == []


def test_mmr_deterministic_tie_breaking():
    q = np.array([1.0, 0.0], dtype=np.float32)
    vecs = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (10, 1))
    candidates = [
        SearchResult(row_idx=5, image_id="img5", score=1.0, rel_path="val2017/img5.jpg"),
        SearchResult(row_idx=2, image_id="img2", score=1.0, rel_path="val2017/img2.jpg"),
        SearchResult(row_idx=9, image_id="img9", score=1.0, rel_path="val2017/img9.jpg"),
    ]
    picked = select_mmr_exploration(q, candidates, vecs, k=3, eta=0.7)
    assert [r.row_idx for r in picked] == [2, 5, 9]


def test_gallery_search_exact_cosine_and_exclusions(tmp_path):
    vecs = np.eye(4, dtype=np.float32)
    index = build_faiss_index(vecs)
    meta = [
        {"row_idx": i, "image_id": f"id_{i}", "rel_path": f"val2017/id_{i}.jpg"}
        for i in range(4)
    ]
    manifest = {
        "cache_version": "1.0",
        "model_id": "test",
        "embedding_dim": 4,
        "num_images": 4,
        "image_ids_sha256": compute_gallery_signature([m["image_id"] for m in meta]),
    }
    gallery = GalleryIndex(vecs, index, meta, manifest, tmp_path)

    res = gallery.search(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), exclude_ids={"id_1"})
    assert [r.image_id for r in res] == ["id_0", "id_2", "id_3"]
