"""Unit tests for gallery cache persistence, validation, index-only rebuild, and mismatch handling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from config import CACHE_INDEX_FILE, CACHE_MANIFEST_FILE, IMAGES_SUBDIR
from src.retrieval import GalleryIndex


class FakeEncoder:
    def __init__(self, model_id: str = "fake/clip-v1", dim: int = 8) -> None:
        self.model_id = model_id
        self.embedding_dim = dim
        self.encode_calls = 0

    def preprocessing_signature(self) -> dict:
        return {
            "backend": "fake",
            "model_id": self.model_id,
            "embedding_dim": self.embedding_dim,
            "image_size": {"shortest_edge": 224},
            "crop_size": {"height": 224, "width": 224},
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
        }

    def encode_images_batch(self, image_paths, batch_size: int = 16) -> np.ndarray:
        self.encode_calls += 1
        rng = np.random.default_rng(123)
        vecs = rng.normal(size=(len(image_paths), self.embedding_dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        return np.ascontiguousarray(vecs, dtype=np.float32)


def _create_dummy_images(data_dir: Path, count: int = 12) -> None:
    img_dir = data_dir / IMAGES_SUBDIR
    img_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        img = Image.new("RGB", (16, 16), color=(i * 10 % 255, 50, 100))
        img.save(img_dir / f"{i:06d}.jpg")


def test_cache_lifecycle_load_rebuild_index_and_mismatch(tmp_path):
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    _create_dummy_images(data_dir, count=12)

    enc1 = FakeEncoder(model_id="fake/clip-v1", dim=8)

    # 1. Initial build encodes gallery
    g1, status1 = GalleryIndex.load_or_build(cache_dir, data_dir, encoder=enc1)
    assert status1 == "encoded_gallery"
    assert enc1.encode_calls == 1
    assert len(g1) == 12

    # 2. Reload reuses cache with zero re-encoding
    g2, status2 = GalleryIndex.load_or_build(cache_dir, data_dir, encoder=enc1)
    assert status2 == "loaded_cache"
    assert enc1.encode_calls == 1
    np.testing.assert_allclose(g2.embeddings, g1.embeddings)

    # 3. Missing FAISS index rebuilds ONLY index from valid embeddings (no re-encoding!)
    (cache_dir / CACHE_INDEX_FILE).unlink()
    g3, status3 = GalleryIndex.load_or_build(cache_dir, data_dir, encoder=enc1)
    assert status3 == "rebuilt_index_from_embeddings"
    assert enc1.encode_calls == 1
    assert (cache_dir / CACHE_INDEX_FILE).is_file()

    # 4. Corrupt FAISS index also rebuilds from valid embeddings
    (cache_dir / CACHE_INDEX_FILE).write_bytes(b"corrupted-index-bytes")
    g4, status4 = GalleryIndex.load_or_build(cache_dir, data_dir, encoder=enc1)
    assert status4 == "rebuilt_index_from_embeddings"
    assert enc1.encode_calls == 1

    # 5. Model mismatch fails when allow_encode=False, and re-encodes when allowed
    enc2 = FakeEncoder(model_id="fake/clip-v2", dim=8)
    with pytest.raises(RuntimeError):
        GalleryIndex.load_or_build(cache_dir, data_dir, encoder=enc2, allow_encode=False)

    g5, status5 = GalleryIndex.load_or_build(cache_dir, data_dir, encoder=enc2, allow_encode=True)
    assert status5 == "encoded_gallery"
    assert enc2.encode_calls == 1
    manifest = json.loads((cache_dir / CACHE_MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["model_id"] == "fake/clip-v2"
