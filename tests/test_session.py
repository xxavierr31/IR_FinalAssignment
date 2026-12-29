"""Unit tests for isolated SearchSession behavior (feedback, MMR disjointness, bookmarks, reset)."""

from __future__ import annotations

import numpy as np

from config import RETRIEVAL_CONFIG
from src.retrieval import GalleryIndex, build_faiss_index, compute_gallery_signature
from src.session import SearchSession


def _make_synthetic_gallery(tmp_path, n: int = 160, dim: int = 16) -> GalleryIndex:
    rng = np.random.default_rng(42)
    vecs = rng.normal(size=(n, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    index = build_faiss_index(vecs)
    meta = [
        {"row_idx": i, "image_id": f"{i:06d}", "rel_path": f"val2017/{i:06d}.jpg"}
        for i in range(n)
    ]
    manifest = {
        "cache_version": "1.0",
        "model_id": "synthetic",
        "embedding_dim": dim,
        "num_images": n,
        "image_ids_sha256": compute_gallery_signature([m["image_id"] for m in meta]),
    }
    return GalleryIndex(vecs, index, meta, manifest, tmp_path)


def test_composed_query_excludes_reference_image(tmp_path):
    gallery = _make_synthetic_gallery(tmp_path)
    ref_id = "000005"
    ref_vec = gallery.get_vector(ref_id)
    text_vec = gallery.get_vector("000010")

    session = SearchSession()
    session.start_query(
        gallery,
        text_vec=text_vec,
        image_vec=ref_vec,
        lam=0.5,
        query_text="test guidance",
        query_image_id=ref_id,
    )

    main_ids = {r.image_id for r in session.main_results}
    explore_ids = {r.image_id for r in session.explore_results}
    assert ref_id not in main_ids
    assert ref_id not in explore_ids
    assert main_ids.isdisjoint(explore_ids)
    assert len(session.main_results) == RETRIEVAL_CONFIG.main_top_k
    assert len(session.explore_results) == RETRIEVAL_CONFIG.explore_k


def test_feedback_exclusions_undo_no_drift_and_reset_preserves_bookmarks(tmp_path):
    gallery = _make_synthetic_gallery(tmp_path)
    q_vec = gallery.get_vector("000000")

    session = SearchSession()
    session.start_query(gallery, text_vec=q_vec, query_text="initial query")
    initial_q0 = session.q0.copy()
    initial_main = [r.image_id for r in session.main_results]

    # Bookmark an item before feedback
    bm_id = session.main_results[0].image_id
    saved, _ = session.toggle_bookmark(bm_id)
    assert saved is True
    assert session.is_bookmarked(bm_id)

    # Mark one positive (from main) and one negative (from explore)
    pos_id = session.main_results[1].image_id
    neg_id = session.explore_results[0].image_id
    session.set_judgment(pos_id, "relevant")
    session.set_judgment(neg_id, "non_relevant")
    # Also mark and undo another item to ensure undo leaves no stale judgment
    undo_id = session.main_results[2].image_id
    session.set_judgment(undo_id, "relevant")
    session.undo_judgment(undo_id)
    assert undo_id not in session.judgments

    session.refine(gallery)
    assert session.round_num == 1
    refined_q = session.q_current.copy()

    # Non-relevant items are excluded from both panels; relevant items remain visible
    # in main results (not repeated in Broader Matches), and panels remain disjoint.
    main_ids = {r.image_id for r in session.main_results}
    explore_ids = {r.image_id for r in session.explore_results}
    assert pos_id in main_ids and pos_id not in explore_ids
    assert neg_id not in main_ids and neg_id not in explore_ids
    assert main_ids.isdisjoint(explore_ids)

    # Calling refine again with no new judgments must not drift or bump round
    session.refine(gallery)
    assert session.round_num == 1
    np.testing.assert_allclose(session.q_current, refined_q, atol=1e-7)

    # Reset restores exact q0, clears judgments, keeps bookmarks intact
    session.reset_feedback(gallery)
    assert session.round_num == 0
    assert session.judgments == {}
    np.testing.assert_allclose(session.q_current, initial_q0, atol=1e-7)
    assert [r.image_id for r in session.main_results] == initial_main
    assert session.bookmarks == [bm_id]

    # Starting a brand-new query also preserves bookmarks
    session.start_query(gallery, text_vec=gallery.get_vector("000003"), query_text="second query")
    assert session.bookmarks == [bm_id]


def test_session_isolation(tmp_path):
    gallery = _make_synthetic_gallery(tmp_path)
    s1 = SearchSession()
    s2 = SearchSession()

    s1.start_query(gallery, text_vec=gallery.get_vector("000001"), query_text="user 1")
    s1.toggle_bookmark("000001")
    s1.set_judgment("000002", "relevant")

    s2.start_query(gallery, text_vec=gallery.get_vector("000020"), query_text="user 2")

    assert s1.bookmarks == ["000001"]
    assert s2.bookmarks == []
    assert s1.judgments == {"000002": "relevant"}
    assert s2.judgments == {}
    assert s1.query_text != s2.query_text
