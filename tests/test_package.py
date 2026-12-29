"""Unit tests for the submission packaging script."""

from __future__ import annotations

import json
import zipfile

import numpy as np

from scripts.package import build_package


def test_package_dry_run_and_validation(tmp_path, monkeypatch):
    # Create a miniature fake workspace to test package filtering
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir(parents=True)
    (root / "cache").mkdir(parents=True)
    (root / "data" / "val2017").mkdir(parents=True)
    (root / ".git").mkdir(parents=True)

    (root / "config.py").write_text("# config\n", encoding="utf-8")
    (root / "requirements.txt").write_text("numpy\n", encoding="utf-8")
    (root / "README.md").write_text("# README\n", encoding="utf-8")
    (root / "main.ipynb").write_text("{}", encoding="utf-8")
    (root / "src" / "app.py").write_text("# app\n", encoding="utf-8")
    (root / "src" / "__pycache__").mkdir()
    (root / "src" / "__pycache__" / "app.cpython-313.pyc").write_bytes(b"pyc")
    (root / "tests" / "test_x.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    (root / "data" / "val2017" / "000001.jpg").write_bytes(b"img")
    (root / ".git" / "config").write_text("secret", encoding="utf-8")

    np.save(root / "cache" / "embeddings.npy", np.ones((2, 4), dtype=np.float32))
    (root / "cache" / "gallery.index").write_bytes(b"idx")
    (root / "cache" / "metadata.json").write_text("[]", encoding="utf-8")
    (root / "cache" / "manifest.json").write_text(
        json.dumps({"model_id": "test", "num_images": 2, "embedding_dim": 4}),
        encoding="utf-8",
    )

    import scripts.package as pkg_mod

    monkeypatch.setattr(pkg_mod, "PROJECT_ROOT", root)
    out_zip = tmp_path / "apcsearch_code.zip"
    build_package(out_zip)

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())

    assert "config.py" in names
    assert "main.ipynb" in names
    assert "README.md" in names
    assert "requirements.txt" in names
    assert "src/app.py" in names
    assert "tests/test_x.py" in names
    assert "cache/embeddings.npy" in names
    assert "cache/gallery.index" not in names
    assert "cache/metadata.json" in names
    assert "cache/manifest.json" in names

    # Must exclude data/, .git/, __pycache__/
    assert not any(n.startswith("data/") for n in names)
    assert not any(n.startswith(".git/") for n in names)
    assert not any("__pycache__" in n for n in names)
