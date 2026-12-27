"""Dataset management for NLVR2 (CIRR image pool) gallery photographs.

Downloads the balanced evaluation Parquet splits from the public Hugging Face
mirror (`lmms-lab/NLVR2`), deduplicates images deterministically by canonical
NLVR2 image ID, validates image readability, and extracts them under
`<data_dir>/nlvr2/`.

Academic attribution:
- Suhr et al., "A Corpus for Reasoning About Natural Language Grounded in
  Photographs" (NLVR2, ACL 2019). Non-commercial research/educational use only.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image

from config import (
    IMAGES_SUBDIR,
    NLVR2_EXPECTED_MIN_COUNT,
    NLVR2_HF_REPO,
    NLVR2_PARQUET_FILES,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class GalleryItem:
    row_idx: int
    image_id: str
    rel_path: str


def list_gallery_images(
    data_dir: Path,
    max_images: int | None = None,
    images_subdir: str = IMAGES_SUBDIR,
) -> list[GalleryItem]:
    """Return deterministically sorted gallery items from data_dir/<images_subdir>."""
    images_dir = Path(data_dir) / images_subdir
    if not images_dir.is_dir():
        return []

    paths = [
        p
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    paths.sort(key=lambda p: (p.stem, p.name))

    if max_images is not None:
        if max_images <= 0:
            raise ValueError(f"max_images must be positive, got {max_images}")
        paths = paths[:max_images]

    return [
        GalleryItem(
            row_idx=idx,
            image_id=p.stem,
            rel_path=f"{images_subdir}/{p.name}",
        )
        for idx, p in enumerate(paths)
    ]


def resolve_image_path(rel_path: str, data_dir: Path) -> Path:
    """Resolve a gallery-relative path against data_dir."""
    return Path(data_dir) / rel_path


def _is_valid_image_bytes(raw: bytes) -> bool:
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
        with Image.open(io.BytesIO(raw)) as im:
            im.convert("RGB")
        return True
    except Exception:
        return False


def ensure_gallery_dataset(
    data_dir: Path,
    expected_min_count: int = NLVR2_EXPECTED_MIN_COUNT,
    hf_repo: str = NLVR2_HF_REPO,
    parquet_files: Sequence[str] = NLVR2_PARQUET_FILES,
    images_subdir: str = IMAGES_SUBDIR,
) -> Path:
    """Ensure deduplicated NLVR2 gallery images exist under data_dir/nlvr2.

    Skips download/extraction if at least expected_min_count images already exist.
    """
    data_dir = Path(data_dir)
    images_dir = data_dir / images_subdir
    images_dir.mkdir(parents=True, exist_ok=True)

    existing = list_gallery_images(data_dir, images_subdir=images_subdir)
    if len(existing) >= expected_min_count:
        print(
            f"[dataset] Found {len(existing)} existing NLVR2 images in {images_dir}.",
            flush=True,
        )
        return images_dir

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    written = 0
    skipped_corrupt = 0

    for rel_parquet in parquet_files:
        print(f"[dataset] Downloading {hf_repo}/{rel_parquet} ...", flush=True)
        local_parquet = hf_hub_download(
            repo_id=hf_repo,
            filename=rel_parquet,
            repo_type="dataset",
        )
        table = pq.read_table(local_parquet, columns=["left_image", "right_image"])
        for col_name in ("left_image", "right_image"):
            for entry in table[col_name].to_pylist():
                if not isinstance(entry, dict):
                    continue
                raw = entry.get("bytes")
                if not raw:
                    continue

                digest = hashlib.sha1(raw).hexdigest()
                if digest in seen_hashes:
                    continue

                raw_path = entry.get("path") or ""
                if raw_path:
                    p = Path(raw_path)
                    img_id = p.stem
                    ext = p.suffix.lower() if p.suffix.lower() in IMAGE_EXTENSIONS else ".png"
                else:
                    img_id = f"nlvr2_{digest[:12]}"
                    ext = ".png"

                if img_id in seen_ids:
                    # Different bytes with same stem -> disambiguate deterministically
                    img_id = f"{img_id}_{digest[:6]}"

                if not _is_valid_image_bytes(raw):
                    skipped_corrupt += 1
                    continue

                seen_hashes.add(digest)
                seen_ids.add(img_id)
                out_path = images_dir / f"{img_id}{ext}"
                if not out_path.is_file():
                    out_path.write_bytes(raw)
                written += 1

        print(
            f"[dataset] Extracted {written} unique images so far (skipped {skipped_corrupt} unreadable).",
            flush=True,
        )

    final_items = list_gallery_images(data_dir, images_subdir=images_subdir)
    if len(final_items) < expected_min_count:
        raise RuntimeError(
            f"Expected at least {expected_min_count} NLVR2 images in {images_dir}, found {len(final_items)}"
        )

    print(
        f"[dataset] Ready: {len(final_items)} unique NLVR2 images in {images_dir}.",
        flush=True,
    )
    return images_dir
