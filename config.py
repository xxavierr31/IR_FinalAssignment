"""Central configuration for CS419 Interactive Multimodal Image Search.

Source root and asset root are independently configurable:
- PROJECT_ROOT defaults to the directory containing this file.
- ASSET_ROOT defaults to PROJECT_ROOT, and can be overridden via the
  IMAGESEARCH_ASSET_ROOT environment variable (e.g. a persistent Google Drive
  folder during Colab development).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_NAME = "nlvr2"
IMAGES_SUBDIR = "nlvr2"


def get_asset_root() -> Path:
    """Return the active asset root (for data/ and cache/)."""
    env_root = os.environ.get("IMAGESEARCH_ASSET_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    return PROJECT_ROOT


def get_data_dir(asset_root: Path | None = None) -> Path:
    root = asset_root if asset_root is not None else get_asset_root()
    return root / "data"


def get_images_dir(asset_root: Path | None = None) -> Path:
    return get_data_dir(asset_root) / IMAGES_SUBDIR


def get_annotations_dir(asset_root: Path | None = None) -> Path:
    return get_data_dir(asset_root) / "annotations"


def get_cache_dir(asset_root: Path | None = None) -> Path:
    root = asset_root if asset_root is not None else get_asset_root()
    return root / "cache"


@dataclass(frozen=True)
class ModelConfig:
    backend: str = "transformers"
    model_id: str = "JUNJIE99/MMRet-large"
    fallback_model_id: str = "openai/clip-vit-large-patch14"
    embedding_dim: int = 768
    batch_size: int = 64
    cache_version: str = "1.0"


@dataclass(frozen=True)
class RetrievalConfig:
    default_lambda: float = 0.5
    rocchio_alpha: float = 1.0
    rocchio_beta: float = 0.75
    rocchio_gamma: float = 0.15
    main_top_k: int = 35
    explore_pool_start: int = 40  # 0-based index => rank 41
    explore_pool_end: int = 120   # exclusive => ranks 41..120 (80 lower-ranked items)
    explore_k: int = 6
    mmr_eta: float = 0.7
    norm_eps: float = 1e-12


MODEL_CONFIG = ModelConfig(
    model_id=os.environ.get("IMAGESEARCH_MODEL_ID", "JUNJIE99/MMRet-large"),
    embedding_dim=int(os.environ.get("IMAGESEARCH_EMBEDDING_DIM", "768")),
    batch_size=int(os.environ.get("IMAGESEARCH_BATCH_SIZE", "64")),
)

RETRIEVAL_CONFIG = RetrievalConfig()

# Public ungated Hugging Face NLVR2 evaluation splits (balanced dev + test_public + test_unseen)
# Used for non-commercial educational/research coursework (Suhr et al., ACL 2019).
NLVR2_HF_REPO = "lmms-lab/NLVR2"
NLVR2_PARQUET_FILES = (
    "data/balanced_dev-00000-of-00001-54ed883ce96f619e.parquet",
    "data/balanced_test_public-00000-of-00002-c989ad9eb1dd7008.parquet",
    "data/balanced_test_public-00001-of-00002-f9a6d537d4449440.parquet",
    "data/balanced_test_unseen-00000-of-00001-0db545679e2f1081.parquet",
)
NLVR2_EXPECTED_MIN_COUNT = 6500

CACHE_EMBEDDINGS_FILE = "embeddings.npy"
CACHE_INDEX_FILE = "gallery.index"
CACHE_METADATA_FILE = "metadata.json"
CACHE_MANIFEST_FILE = "manifest.json"
