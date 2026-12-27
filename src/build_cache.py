"""CLI entry point to download NLVR2 gallery images, encode with MMRet-large, and validate cache."""

from __future__ import annotations

import argparse
import time

from config import (
    MODEL_CONFIG,
    NLVR2_EXPECTED_MIN_COUNT,
    get_asset_root,
    get_cache_dir,
    get_data_dir,
)
from src.dataset import ensure_gallery_dataset
from src.encoder import CLIPEncoder
from src.retrieval import GalleryIndex


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or validate NLVR2 MMRet-large/FAISS cache.")
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Optional subset size (e.g. 150) for quick model verification.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=MODEL_CONFIG.model_id,
        help=f"HuggingFace CLIP/MMRet model ID (default: {MODEL_CONFIG.model_id}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=MODEL_CONFIG.batch_size,
        help=f"Batch size for image encoding (default: {MODEL_CONFIG.batch_size}).",
    )
    parser.add_argument(
        "--smoke-query",
        type=str,
        default="two dogs playing on grass",
        help="Run a quick text query smoke test after building/loading.",
    )
    parser.add_argument(
        "--cache-subdir",
        type=str,
        default="",
        help="Optional subdirectory under cache/ (e.g. 'subset_150') so full cache is untouched.",
    )
    args = parser.parse_args()

    asset_root = get_asset_root()
    data_dir = get_data_dir(asset_root)
    cache_dir = get_cache_dir(asset_root)
    if args.cache_subdir:
        cache_dir = cache_dir / args.cache_subdir

    print(f"[build_cache] Asset root: {asset_root}", flush=True)
    print(f"[build_cache] Data dir:   {data_dir}", flush=True)
    print(f"[build_cache] Cache dir:  {cache_dir}", flush=True)

    t0 = time.time()
    ensure_gallery_dataset(data_dir, expected_min_count=NLVR2_EXPECTED_MIN_COUNT)
    encoder = CLIPEncoder(model_id=args.model_id)
    gallery, status = GalleryIndex.load_or_build(
        cache_dir=cache_dir,
        data_dir=data_dir,
        encoder=encoder,
        max_images=args.subset,
        batch_size=args.batch_size,
    )
    elapsed = time.time() - t0
    print(
        f"[build_cache] Done ({status}): {len(gallery)} images, "
        f"dim={gallery.embeddings.shape[1]}, elapsed={elapsed:.1f}s",
        flush=True,
    )

    if args.smoke_query:
        q = encoder.encode_text(args.smoke_query)
        top5 = gallery.search(q, top_k=5)
        print(f"[build_cache] Smoke query: {args.smoke_query!r}", flush=True)
        for rank, r in enumerate(top5, 1):
            print(f"  #{rank}: {r.image_id} (score={r.score:.4f}, path={r.rel_path})", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
