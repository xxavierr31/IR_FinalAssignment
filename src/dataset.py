"""Dataset management for COCO val2017 gallery images."""

from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import requests

from config import COCO_VAL2017_EXPECTED_COUNT, COCO_VAL2017_URLS

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class GalleryItem:
    row_idx: int
    image_id: str
    rel_path: str


def list_gallery_images(
    data_dir: Path,
    max_images: int | None = None,
) -> list[GalleryItem]:
    """Return deterministically sorted gallery items from data_dir/val2017."""
    images_dir = Path(data_dir) / "val2017"
    if not images_dir.is_dir():
        return []

    paths = [
        p
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    # Deterministic ordering by image_id (filename stem), then filename
    paths.sort(key=lambda p: (p.stem, p.name))

    if max_images is not None:
        if max_images <= 0:
            raise ValueError(f"max_images must be positive, got {max_images}")
        paths = paths[:max_images]

    items: list[GalleryItem] = []
    for idx, p in enumerate(paths):
        items.append(
            GalleryItem(
                row_idx=idx,
                image_id=p.stem,
                rel_path=f"val2017/{p.name}",
            )
        )
    return items


def resolve_image_path(rel_path: str, data_dir: Path) -> Path:
    """Resolve a gallery-relative path against data_dir."""
    return Path(data_dir) / rel_path


def _download_file(
    url: str,
    dest_path: Path,
    chunk_size: int = 1024 * 1024,
    progress_cb: Callable[[int, int], None] | None = None,
) -> None:
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        last_reported_pct = -1
        with open(part_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if progress_cb is not None:
                    progress_cb(downloaded, total)
                elif total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct >= last_reported_pct + 10:
                        last_reported_pct = pct
                        mb_done = downloaded / (1024 * 1024)
                        mb_tot = total / (1024 * 1024)
                        print(
                            f"[dataset] Downloading val2017.zip: {pct}% ({mb_done:.1f}/{mb_tot:.1f} MB)",
                            flush=True,
                        )
    shutil.move(str(part_path), str(dest_path))


def ensure_coco_val2017(
    data_dir: Path,
    expected_count: int = COCO_VAL2017_EXPECTED_COUNT,
    remove_zip: bool = True,
    progress_cb: Callable[[int, int], None] | None = None,
) -> Path:
    """Ensure COCO val2017 images exist under data_dir/val2017.

    If already present with at least expected_count images, skips download.
    """
    data_dir = Path(data_dir)
    images_dir = data_dir / "val2017"
    data_dir.mkdir(parents=True, exist_ok=True)

    existing = list_gallery_images(data_dir)
    if len(existing) >= expected_count:
        print(
            f"[dataset] Found {len(existing)} existing images in {images_dir}.",
            flush=True,
        )
        return images_dir

    zip_path = data_dir / "val2017.zip"
    if not zip_path.is_file():
        last_err: Exception | None = None
        for url in COCO_VAL2017_URLS:
            try:
                print(f"[dataset] Downloading COCO val2017 from {url} ...", flush=True)
                _download_file(url, zip_path, progress_cb=progress_cb)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                print(f"[dataset] Download failed from {url}: {exc}", flush=True)
        if last_err is not None:
            raise RuntimeError(
                f"Failed to download COCO val2017 from all mirror URLs: {last_err}"
            ) from last_err

    print(f"[dataset] Extracting {zip_path} into {data_dir} ...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)

    if remove_zip and zip_path.is_file():
        zip_path.unlink()

    extracted = list_gallery_images(data_dir)
    if len(extracted) < expected_count:
        raise RuntimeError(
            f"Expected at least {expected_count} images in {images_dir}, found {len(extracted)}"
        )

    print(f"[dataset] Ready: {len(extracted)} images in {images_dir}.", flush=True)
    return images_dir
