"""Package the lightweight Colab setup bundle (`apcsearch_code.zip`) from the tested workspace.

Includes:
- Source code (`config.py`, `src/`, `tests/`, `requirements.txt`, `README.md`, `main.ipynb`)
- Validated gallery cache (`cache/embeddings.npy`, `cache/metadata.json`, `cache/manifest.json`;
  `cache/gallery.index` is omitted to halve archive size and rebuilt in milliseconds from
  `embeddings.npy` by `GalleryIndex.load_or_build`)

Excludes:
- Git history, local virtual environments, dataset images (`data/`), model weights,
  credentials, logs, dev-only scripts/caches, and nested ZIP archives.

Place the generated `apcsearch_code.zip` alongside `main.ipynb`, `README.md`, your
report/slides, and your video demo inside the final `<StudentID>.zip` submission.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_SOURCE_FILES = [
    "config.py",
    "requirements.txt",
    "README.md",
    "main.ipynb",
]

SOURCE_DIRS = [
    "src",
    "tests",
]

REQUIRED_CACHE_FILES = [
    "cache/embeddings.npy",
    "cache/metadata.json",
    "cache/manifest.json",
]

SKIP_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".ipynb_checkpoints",
    ".git",
    ".venv",
    "venv",
}

SKIP_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".DS_Store",
    ".log",
    ".zip",
    ".tar",
    ".gz",
}


def should_skip(path: Path) -> bool:
    if any(part in SKIP_DIR_NAMES for part in path.parts):
        return True
    if path.name == ".DS_Store" or path.suffix in SKIP_SUFFIXES:
        return True
    return False


def build_package(output_path: Path, allow_missing_cache: bool = False) -> Path:
    missing: list[str] = []
    files_to_add: list[tuple[Path, str]] = []

    for rel in REQUIRED_SOURCE_FILES:
        p = PROJECT_ROOT / rel
        if not p.is_file():
            missing.append(rel)
        else:
            files_to_add.append((p, rel))

    for d in SOURCE_DIRS:
        dir_path = PROJECT_ROOT / d
        if not dir_path.is_dir():
            missing.append(f"{d}/")
            continue
        for p in sorted(dir_path.rglob("*")):
            if p.is_file() and not should_skip(p.relative_to(PROJECT_ROOT)):
                files_to_add.append((p, p.relative_to(PROJECT_ROOT).as_posix()))

    cache_missing: list[str] = []
    for rel in REQUIRED_CACHE_FILES:
        p = PROJECT_ROOT / rel
        if not p.is_file():
            cache_missing.append(rel)
        else:
            files_to_add.append((p, rel))

    if cache_missing and not allow_missing_cache:
        missing.extend(cache_missing)

    if missing:
        raise FileNotFoundError(
            "Cannot build submission ZIP; missing required files:\n  - "
            + "\n  - ".join(missing)
        )

    # Sanity-check manifest JSON if present
    manifest_path = PROJECT_ROOT / "cache/manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(
            f"[package] Including validated cache: model={manifest.get('model_id')}, "
            f"num_images={manifest.get('num_images')}, dim={manifest.get('embedding_dim')}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for abs_path, arcname in files_to_add:
            zf.write(abs_path, arcname)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[package] Created {output_path} ({len(files_to_add)} files, {size_mb:.2f} MB)")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Package CS419 Colab setup bundle (apcsearch_code.zip).")
    parser.add_argument(
        "-o",
        "--output",
        default=str(PROJECT_ROOT / "apcsearch_code.zip"),
        help="Output ZIP path (default: apcsearch_code.zip)",
    )
    parser.add_argument(
        "--allow-missing-cache",
        action="store_true",
        help="Allow packaging without cache/ files (for dry runs only).",
    )
    args = parser.parse_args()
    try:
        build_package(Path(args.output), allow_missing_cache=args.allow_missing_cache)
        return 0
    except Exception as exc:
        print(f"[package] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
