"""FAISS exact cosine retrieval, multimodal query fusion, cache management, and MMR exploration."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np

from config import (
    CACHE_EMBEDDINGS_FILE,
    CACHE_INDEX_FILE,
    CACHE_MANIFEST_FILE,
    CACHE_METADATA_FILE,
    MODEL_CONFIG,
    RETRIEVAL_CONFIG,
)
from src.dataset import GalleryItem, list_gallery_images, resolve_image_path
from src.feedback import l2_normalize


@dataclass(frozen=True)
class SearchResult:
    row_idx: int
    image_id: str
    score: float
    rel_path: str


def fuse_query(
    text_vec: np.ndarray | None = None,
    image_vec: np.ndarray | None = None,
    lam: float = RETRIEVAL_CONFIG.default_lambda,
    eps: float = RETRIEVAL_CONFIG.norm_eps,
    preserve_raw_norms: bool = True,
) -> np.ndarray:
    """Fuse text and/or image embeddings into a single unit-norm float32 query.

    - Text only:     q0 = norm(t)  (lam ignored)
    - Image only:    q0 = norm(i)  (lam ignored)
    - Image + text:
      - When preserve_raw_norms=True (default, matching MMRet-large):
        q0 = norm((1 - lam) * i_raw + lam * t_raw)
        so lam = 0.0 -> pure image, lam = 0.5 -> exact MMRet native norm(i_raw + t_raw),
        and lam = 1.0 -> pure text.
      - When preserve_raw_norms=False:
        q0 = norm((1 - lam) * norm(i) + lam * norm(t)).
    """
    if text_vec is None and image_vec is None:
        raise ValueError("Provide at least a text query or a reference image.")

    t_raw = None
    t_norm = None
    if text_vec is not None:
        t_raw = np.asarray(text_vec, dtype=np.float64).reshape(-1)
        t_norm = l2_normalize(t_raw, eps=eps)
        if t_norm is None:
            raise ValueError("Text embedding is empty, non-finite, or zero-norm.")

    i_raw = None
    i_norm = None
    if image_vec is not None:
        i_raw = np.asarray(image_vec, dtype=np.float64).reshape(-1)
        i_norm = l2_normalize(i_raw, eps=eps)
        if i_norm is None:
            raise ValueError("Image embedding is empty, non-finite, or zero-norm.")

    if t_norm is not None and i_norm is None:
        return t_norm
    if i_norm is not None and t_norm is None:
        return i_norm

    assert t_norm is not None and i_norm is not None
    assert t_raw is not None and i_raw is not None
    if t_norm.shape != i_norm.shape:
        raise ValueError(
            f"Text embedding shape {t_norm.shape} != image embedding shape {i_norm.shape}"
        )

    lam_f = float(lam)
    if not (0.0 <= lam_f <= 1.0):
        raise ValueError(f"Lambda must be in [0, 1], got {lam_f}")

    if lam_f == 0.0:
        return i_norm.copy()
    if lam_f == 1.0:
        return t_norm.copy()

    if preserve_raw_norms:
        fused = (1.0 - lam_f) * i_raw + lam_f * t_raw
    else:
        fused = (1.0 - lam_f) * i_norm.astype(np.float64) + lam_f * t_norm.astype(np.float64)
    normed = l2_normalize(fused, eps=eps)
    if normed is None:
        # Degenerate cancellation (e.g. exact opposite vectors at lam=0.5)
        return t_norm.copy() if lam_f >= 0.5 else i_norm.copy()
    return normed


def compute_gallery_signature(image_ids: Sequence[str]) -> str:
    """Deterministic SHA-256 signature over ordered gallery image IDs."""
    h = hashlib.sha256()
    for img_id in image_ids:
        h.update(img_id.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Build an exact FAISS IndexFlatIP over L2-normalized float32 embeddings."""
    arr = np.ascontiguousarray(embeddings, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D embeddings, got shape {arr.shape}")
    index = faiss.IndexFlatIP(arr.shape[1])
    index.add(arr)
    return index


def select_mmr_exploration(
    query_vec: np.ndarray,
    candidates: Sequence[SearchResult],
    embeddings: np.ndarray,
    k: int = RETRIEVAL_CONFIG.explore_k,
    eta: float = RETRIEVAL_CONFIG.mmr_eta,
) -> list[SearchResult]:
    """Select up to k diverse candidates using Maximal Marginal Relevance (MMR).

    Formula:
        score(x) = eta * cos(q, x) - (1 - eta) * max_{y in S} cos(x, y)

    - First candidate (when S is empty) is chosen by highest query cosine similarity.
    - Deterministic tie-breaking by (-mmr_score, -query_sim, row_idx).
    - Returns fewer than k results when candidates are exhausted.
    """
    if k <= 0 or not candidates:
        return []

    q = l2_normalize(query_vec)
    if q is None:
        raise ValueError("Invalid query vector for MMR selection.")

    m = len(candidates)
    target_k = min(k, m)
    cand_rows = [c.row_idx for c in candidates]
    cand_vecs = np.asarray(embeddings[cand_rows], dtype=np.float64)
    q_sims = cand_vecs @ q.astype(np.float64)

    selected_indices: list[int] = []
    remaining = list(range(m))

    # First selection: highest query similarity, tie-break by smallest row_idx
    first_pos = max(
        remaining,
        key=lambda idx: (round(float(q_sims[idx]), 12), -candidates[idx].row_idx),
    )
    selected_indices.append(first_pos)
    remaining.remove(first_pos)

    if target_k == 1:
        return [candidates[first_pos]]

    max_sim_to_selected = cand_vecs @ cand_vecs[first_pos]

    while len(selected_indices) < target_k and remaining:
        best_idx = max(
            remaining,
            key=lambda idx: (
                round(
                    float(eta) * float(q_sims[idx])
                    - (1.0 - float(eta)) * float(max_sim_to_selected[idx]),
                    12,
                ),
                round(float(q_sims[idx]), 12),
                -candidates[idx].row_idx,
            ),
        )
        selected_indices.append(best_idx)
        remaining.remove(best_idx)
        if len(selected_indices) < target_k and remaining:
            new_sims = cand_vecs @ cand_vecs[best_idx]
            max_sim_to_selected = np.maximum(max_sim_to_selected, new_sims)

    return [candidates[i] for i in selected_indices]


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".npy", dir=str(path.parent))
    os.close(fd)
    try:
        np.save(tmp_name, np.ascontiguousarray(array, dtype=np.float32))
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_faiss(path: Path, index: faiss.Index) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    os.close(fd)
    try:
        faiss.write_index(index, tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _validate_embeddings_and_manifest(
    cache_dir: Path,
    expected_spec: dict[str, Any] | None,
    gallery_items: Sequence[GalleryItem] | None,
    cache_version: str = MODEL_CONFIG.cache_version,
) -> tuple[bool, str, np.ndarray | None, list[dict[str, Any]] | None, dict[str, Any] | None]:
    emb_path = cache_dir / CACHE_EMBEDDINGS_FILE
    meta_path = cache_dir / CACHE_METADATA_FILE
    manifest_path = cache_dir / CACHE_MANIFEST_FILE

    for p in (emb_path, meta_path, manifest_path):
        if not p.is_file():
            return False, f"Missing cache file: {p.name}", None, None, None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        embeddings = np.load(emb_path)
    except Exception as exc:
        return False, f"Corrupt cache file: {exc}", None, None, None

    if manifest.get("cache_version") != cache_version:
        return (
            False,
            f"Cache version mismatch: found {manifest.get('cache_version')!r}, expected {cache_version!r}",
            None,
            None,
            None,
        )

    if not isinstance(metadata, list) or len(metadata) == 0:
        return False, "Metadata is empty or invalid.", None, None, None

    if embeddings.ndim != 2 or embeddings.dtype != np.float32:
        return (
            False,
            f"Embeddings invalid shape/dtype: {embeddings.shape} {embeddings.dtype}",
            None,
            None,
            None,
        )

    if embeddings.shape[0] != len(metadata):
        return (
            False,
            f"Embeddings rows ({embeddings.shape[0]}) != metadata entries ({len(metadata)})",
            None,
            None,
            None,
        )

    if embeddings.shape[0] != manifest.get("num_images"):
        return False, "Embeddings row count mismatches manifest num_images.", None, None, None

    if embeddings.shape[1] != manifest.get("embedding_dim"):
        return False, "Embeddings dim mismatches manifest embedding_dim.", None, None, None

    if not np.all(np.isfinite(embeddings)):
        return False, "Embeddings contain NaN or Inf.", None, None, None

    norms = np.linalg.norm(embeddings.astype(np.float64), axis=1)
    if np.max(np.abs(norms - 1.0)) > 1e-2:
        return False, "Cached embeddings are not L2-normalized.", None, None, None

    meta_ids = [item["image_id"] for item in metadata]
    if compute_gallery_signature(meta_ids) != manifest.get("image_ids_sha256"):
        return False, "Metadata image IDs/order mismatch manifest signature.", None, None, None

    if expected_spec is not None:
        if manifest.get("model_id") != expected_spec.get("model_id"):
            return (
                False,
                f"Model mismatch: cache has {manifest.get('model_id')!r}, expected {expected_spec.get('model_id')!r}",
                None,
                None,
                None,
            )
        if manifest.get("embedding_dim") != expected_spec.get("embedding_dim"):
            return False, "Embedding dimension mismatch with active encoder.", None, None, None
        def _norm_prep_val(v: Any) -> Any:
            if isinstance(v, dict):
                return {k: _norm_prep_val(val) for k, val in v.items() if val is not None}
            return v

        cached_prep = manifest.get("preprocessing", {})
        for key in ("backend", "model_id", "image_size", "crop_size", "image_mean", "image_std"):
            if key in expected_spec and _norm_prep_val(cached_prep.get(key)) != _norm_prep_val(expected_spec.get(key)):
                return (
                    False,
                    f"Preprocessing mismatch on '{key}': cache={cached_prep.get(key)!r} vs active={expected_spec.get(key)!r}",
                    None,
                    None,
                    None,
                )

    if gallery_items is not None:
        disk_ids = [item.image_id for item in gallery_items]
        if compute_gallery_signature(disk_ids) != manifest.get("image_ids_sha256"):
            return (
                False,
                f"Gallery on disk ({len(disk_ids)} images) differs from cached gallery ({len(meta_ids)} images).",
                None,
                None,
                None,
            )

    return True, "ok", np.ascontiguousarray(embeddings, dtype=np.float32), metadata, manifest


def _validate_faiss_index(index: faiss.Index, embeddings: np.ndarray) -> bool:
    if index.ntotal != embeddings.shape[0] or index.d != embeddings.shape[1]:
        return False
    # Spot-check that index vectors match embeddings[0]
    probe = embeddings[0:1]
    scores, ids = index.search(probe, 1)
    if ids.shape != (1, 1) or scores.shape != (1, 1):
        return False
    expected_sim = float(np.dot(embeddings[0], embeddings[int(ids[0, 0])]))
    if abs(float(scores[0, 0]) - expected_sim) > 1e-3:
        return False
    if float(scores[0, 0]) < 0.99:
        return False
    return True


class GalleryIndex:
    """Validated in-memory gallery embeddings, exact FAISS IndexFlatIP, and metadata."""

    def __init__(
        self,
        embeddings: np.ndarray,
        index: faiss.IndexFlatIP,
        metadata: list[dict[str, Any]],
        manifest: dict[str, Any],
        data_dir: Path,
    ) -> None:
        self.embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index = index
        self.metadata = metadata
        self.manifest = manifest
        self.data_dir = Path(data_dir)
        self.id_to_row: dict[str, int] = {
            item["image_id"]: int(item["row_idx"]) for item in metadata
        }

    def __len__(self) -> int:
        return len(self.metadata)

    def has_image(self, image_id: str) -> bool:
        return image_id in self.id_to_row

    def get_row_idx(self, image_id: str) -> int:
        return self.id_to_row[image_id]

    def get_vector(self, image_id: str) -> np.ndarray:
        return self.embeddings[self.id_to_row[image_id]]

    def get_vectors(self, image_ids: Sequence[str]) -> np.ndarray:
        rows = [self.id_to_row[img_id] for img_id in image_ids]
        return self.embeddings[rows]

    def get_metadata(self, image_id: str) -> dict[str, Any]:
        return self.metadata[self.id_to_row[image_id]]

    def get_image_path(self, image_id: str) -> Path:
        item = self.get_metadata(image_id)
        return resolve_image_path(item["rel_path"], self.data_dir)

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int | None = None,
        exclude_ids: set[str] | Sequence[str] | None = None,
    ) -> list[SearchResult]:
        """Exact cosine similarity search over the full gallery with deterministic tie-breaking."""
        q = l2_normalize(query_vec)
        if q is None:
            raise ValueError("Cannot search with an empty, non-finite, or zero-norm query vector.")

        excluded = set(exclude_ids) if exclude_ids else set()
        n = self.index.ntotal
        scores, indices = self.index.search(q[None, :], n)

        results: list[SearchResult] = []
        for raw_score, raw_idx in zip(scores[0], indices[0]):
            row_idx = int(raw_idx)
            if row_idx < 0:
                continue
            item = self.metadata[row_idx]
            img_id = item["image_id"]
            if img_id in excluded:
                continue
            results.append(
                SearchResult(
                    row_idx=row_idx,
                    image_id=img_id,
                    score=float(raw_score),
                    rel_path=item["rel_path"],
                )
            )

        # Deterministic ordering: highest score first, tie-break by smaller row_idx
        results.sort(key=lambda r: (-round(r.score, 7), r.row_idx))
        if top_k is not None:
            return results[:top_k]
        return results

    @classmethod
    def save_cache(
        cls,
        cache_dir: Path,
        embeddings: np.ndarray,
        index: faiss.Index,
        metadata: list[dict[str, Any]],
        manifest: dict[str, Any],
    ) -> None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_npy(cache_dir / CACHE_EMBEDDINGS_FILE, embeddings)
        _atomic_write_faiss(cache_dir / CACHE_INDEX_FILE, index)
        _atomic_write_json(cache_dir / CACHE_METADATA_FILE, metadata)
        _atomic_write_json(cache_dir / CACHE_MANIFEST_FILE, manifest)

    @classmethod
    def load_or_build(
        cls,
        cache_dir: Path,
        data_dir: Path,
        encoder: Any = None,
        expected_spec: dict[str, Any] | None = None,
        max_images: int | None = None,
        allow_encode: bool = True,
        batch_size: int = MODEL_CONFIG.batch_size,
        cache_version: str = MODEL_CONFIG.cache_version,
    ) -> tuple[GalleryIndex, str]:
        """Load a validated gallery cache, rebuild missing index, or encode gallery if needed.

        Returns (gallery_index, status) where status is one of:
        - "loaded_cache"
        - "rebuilt_index_from_embeddings"
        - "encoded_gallery"
        """
        cache_dir = Path(cache_dir)
        data_dir = Path(data_dir)

        if expected_spec is None and encoder is not None:
            expected_spec = encoder.preprocessing_signature()

        gallery_items = list_gallery_images(data_dir, max_images=max_images)
        items_for_check = gallery_items if gallery_items else None

        ok, reason, embeddings, metadata, manifest = _validate_embeddings_and_manifest(
            cache_dir=cache_dir,
            expected_spec=expected_spec,
            gallery_items=items_for_check,
            cache_version=cache_version,
        )

        if ok and embeddings is not None and metadata is not None and manifest is not None:
            index_path = cache_dir / CACHE_INDEX_FILE
            if index_path.is_file():
                try:
                    index = faiss.read_index(str(index_path))
                    if _validate_faiss_index(index, embeddings):
                        print(
                            f"[retrieval] Loaded valid gallery cache ({len(metadata)} images, "
                            f"model={manifest.get('model_id')}).",
                            flush=True,
                        )
                        return cls(embeddings, index, metadata, manifest, data_dir), "loaded_cache"
                    print("[retrieval] Cached FAISS index is incompatible; rebuilding from vectors...", flush=True)
                except Exception as exc:
                    print(f"[retrieval] Failed to read FAISS index ({exc}); rebuilding from vectors...", flush=True)
            else:
                print("[retrieval] FAISS index missing; rebuilding from valid cached vectors...", flush=True)

            index = build_faiss_index(embeddings)
            _atomic_write_faiss(index_path, index)
            return cls(embeddings, index, metadata, manifest, data_dir), "rebuilt_index_from_embeddings"

        print(f"[retrieval] Cache invalid or missing ({reason}).", flush=True)
        if not allow_encode or encoder is None:
            raise RuntimeError(
                f"Gallery cache is unavailable or incompatible ({reason}), and re-encoding is disabled."
            )

        if not gallery_items:
            raise FileNotFoundError(
                f"No gallery images found under {data_dir}. Download the gallery dataset first."
            )

        print(
            f"[retrieval] Encoding {len(gallery_items)} images with {encoder.model_id} ...",
            flush=True,
        )
        image_paths = [resolve_image_path(item.rel_path, data_dir) for item in gallery_items]
        embeddings = encoder.encode_images_batch(image_paths, batch_size=batch_size)
        index = build_faiss_index(embeddings)

        metadata = [
            {
                "row_idx": item.row_idx,
                "image_id": item.image_id,
                "rel_path": item.rel_path,
            }
            for item in gallery_items
        ]
        prep_sig = encoder.preprocessing_signature()
        manifest = {
            "cache_version": cache_version,
            "model_id": prep_sig["model_id"],
            "backend": prep_sig["backend"],
            "embedding_dim": int(embeddings.shape[1]),
            "num_images": len(metadata),
            "image_ids_sha256": compute_gallery_signature([m["image_id"] for m in metadata]),
            "preprocessing": prep_sig,
        }
        cls.save_cache(cache_dir, embeddings, index, metadata, manifest)
        print(f"[retrieval] Saved gallery cache to {cache_dir} ({len(metadata)} images).", flush=True)
        return cls(embeddings, index, metadata, manifest, data_dir), "encoded_gallery"
