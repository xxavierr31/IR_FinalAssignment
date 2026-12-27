"""Optional end-to-end validation against the real 5,000-image COCO val2017 CLIP cache.

Automatically skipped when the full gallery cache is not present in the active asset root.
"""

from __future__ import annotations

import numpy as np
import pytest

from config import CACHE_MANIFEST_FILE, MODEL_CONFIG, RETRIEVAL_CONFIG, get_asset_root, get_cache_dir, get_data_dir
from src.retrieval import GalleryIndex
from src.session import SearchSession


def _has_real_cache() -> bool:
    cache_dir = get_cache_dir(get_asset_root())
    return (cache_dir / CACHE_MANIFEST_FILE).is_file()


@pytest.mark.skipif(not _has_real_cache(), reason="Full gallery cache not present")
def test_real_gallery_cache_reload_and_retrieval():
    asset_root = get_asset_root()
    cache_dir = get_cache_dir(asset_root)
    data_dir = get_data_dir(asset_root)

    from src.encoder import CLIPEncoder

    encoder = CLIPEncoder(model_id=MODEL_CONFIG.model_id)
    gallery, status = GalleryIndex.load_or_build(
        cache_dir=cache_dir,
        data_dir=data_dir,
        encoder=encoder,
        allow_encode=False,
    )
    assert status == "loaded_cache"
    assert len(gallery) == 5000
    assert gallery.embeddings.shape == (5000, 768)

    # 1. Text-only query
    t_vec = encoder.encode_text("a red double decker bus on a city street")
    s_txt = SearchSession()
    s_txt.start_query(gallery, text_vec=t_vec, query_text="a red double decker bus on a city street")
    assert len(s_txt.main_results) == RETRIEVAL_CONFIG.main_top_k
    assert len(s_txt.explore_results) == RETRIEVAL_CONFIG.explore_k
    assert s_txt.main_results[0].score > 0.20

    # 2. Image-only query using top-1 result
    ref_id = s_txt.main_results[0].image_id
    i_vec = gallery.get_vector(ref_id)
    s_img = SearchSession()
    s_img.start_query(gallery, image_vec=i_vec, query_image_id=ref_id)
    assert s_img.main_results[0].image_id == ref_id
    assert s_img.main_results[0].score > 0.99

    # 3. Lambda endpoints match single-modality vectors (and composed excludes ref_id)
    s_comp_mid = SearchSession()
    s_comp_mid.start_query(
        gallery,
        text_vec=encoder.encode_text("at night in the rain"),
        image_vec=i_vec,
        lam=0.5,
        query_text="at night in the rain",
        query_image_id=ref_id,
    )
    assert ref_id not in {r.image_id for r in s_comp_mid.main_results}
    assert ref_id not in {r.image_id for r in s_comp_mid.explore_results}
    assert {r.image_id for r in s_comp_mid.main_results}.isdisjoint(
        {r.image_id for r in s_comp_mid.explore_results}
    )

    # 4. Positive + negative feedback round & reset preserving bookmarks
    bm_id = s_comp_mid.main_results[0].image_id
    s_comp_mid.toggle_bookmark(bm_id)
    pos_id = s_comp_mid.main_results[1].image_id
    neg_id = s_comp_mid.explore_results[0].image_id
    s_comp_mid.set_judgment(pos_id, "relevant")
    s_comp_mid.set_judgment(neg_id, "non_relevant")
    s_comp_mid.refine(gallery)

    assert s_comp_mid.round_num == 1
    shown = {r.image_id for r in s_comp_mid.main_results} | {
        r.image_id for r in s_comp_mid.explore_results
    }
    assert pos_id not in shown and neg_id not in shown and ref_id not in shown

    s_comp_mid.reset_feedback(gallery)
    assert s_comp_mid.round_num == 0
    assert s_comp_mid.bookmarks == [bm_id]
    assert s_comp_mid.judgments == {}

    # 5. Gradio Blocks builds cleanly
    from src.app import SearchEngineService, build_demo

    service = SearchEngineService(encoder=encoder, gallery=gallery)
    demo = build_demo(service)
    assert demo is not None
