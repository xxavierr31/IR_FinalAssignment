# CS419 — Interactive Multimodal Image Search (`APCSearch Extended`)

**Author:** Nguyễn Anh Khôi (`24125060`)  
**Course:** CS419 — Information Retrieval  
**Video Demo:** https://youtu.be/BNZxvKsV3V8

A training-free interactive multimodal image search engine built with **`JUNJIE99/MMRet-large`** (a CLIP ViT-L/14 multimodal retriever fine-tuned on MegaPairs, loaded natively via HuggingFace `transformers.CLIPModel`), exact **FAISS (`IndexFlatIP`)** cosine retrieval over **NLVR2** (`lmms-lab/NLVR2`, ~6,720 unique paired/clustered real-world photographs), composed image–text queries, cumulative **Rocchio** relevance feedback, **Maximal Marginal Relevance (MMR)** exploration (**Broader Matches**), and a per-session Saved Collection in **Gradio**.

---

## Features

- **Multimodal Retrieval:**
  - Text-only search (`q0 = norm(t)`), image-only search (`q0 = norm(i)`), and composed image + text search (`q0 = norm((1 - λ) · i_raw + λ · t_raw)` using `MMRet-large`'s raw projected features so `λ = 0.50` reproduces `MMRet-large`'s native `encode_multimodal` norm-weighted fusion).
  - Adjustable **Modality Balance** slider (`λ ∈ [0, 1]`, default `0.5`: `0 = Image`, `0.5 = default balance` matching `MMRet-large`, `1 = Text only`; ignored on single-modality queries).
  - Automatically excludes the exact reference image in composed queries when reusing a gallery image.
  - Note: Composed retrieval blends visual similarity with textual guidance rather than guaranteeing exact relative editing or instance preservation.
- **Iterative Relevance Feedback:**
  - Enter **Refine Results** mode to mark any result as **Relevant** or **Not Relevant**, toggle labels, or remove judgments from the floating Inspector dock.
  - Cumulative **Rocchio** query update anchored strictly on the original query `q0`, with cross-modal score-spread calibration (`s_±`):
    `q_next = norm(1.0 * q0 + 0.75 * s_+ * mean(pos) - 0.15 * s_- * mean(neg))`
    (skips empty centroid terms, preserves negative dimensions, falls back to `q0` if degenerate, hides Not Relevant items from subsequent rounds while keeping Relevant items visible in the main grid, and excludes all judged IDs from Broader Matches).
  - **Reset** restores `q0` and clears judgments without losing bookmarks.
- **MMR Exploration Drawer — Broader Matches:**
  - Main panel displays the top 35 eligible images (`5×7` grid) ranked by cosine similarity.
  - Slide-in **Broader Matches** drawer selects an initial batch of 6 diverse candidates from eligible ranks 41–120 via **MMR** (`η = 0.7`, deterministic tie-breaking), strictly disjoint from the main panel and judged items, with **Load 6 More** pagination across the remaining pool and one-click Relevant selection.
- **Saved Collection & Query Reuse:**
  - Bookmark/unbookmark images independently of relevance judgments.
  - Bookmarks persist across feedback resets and new queries within a session.
  - Reuse any result or bookmarked image as a reference image with one click, or inspect full-resolution images in the fullscreen Zoom viewer.
- **Per-User Session Isolation:** All query vectors, judgments, selections, and bookmarks are isolated per Gradio session via `gr.State`.

---

## Quick Start (Google Colab — Recommended)

No Colab CLI, private GitHub access, or Google Drive mount is required.

1. Open `main.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Optionally enable a GPU runtime (`Runtime → Change runtime type → T4 GPU`; CPU fallback uses the same `MMRet-large` model and bundled cache).
3. *(Recommended, faster)* Upload `apcsearch_code.zip` (bundled inside `24125060.zip`) into Colab's left **Files** sidebar (`/content/`).
4. Click **`Runtime → Run all`**.
   - Cell 1 automatically detects and extracts an already-uploaded `apcsearch_code.zip` in `/content/` (no duplicate upload). If you skipped Step 3, Cell 1 will fall back to an inline upload prompt.
5. Remaining cells install `requirements.txt`, download the public `lmms-lab/NLVR2` balanced Parquet splits and extract unique gallery images if absent (~680 MB, ~20–30 s on Colab), validate the bundled `cache/` (rebuilding `gallery.index` from `embeddings.npy` in milliseconds without re-encoding), and launch the Gradio web app.

> **Note:** Keep the Colab notebook and runtime connected (with Cell 4 running) while using the Gradio web app. Stopping Cell 4 or disconnecting the Colab runtime shuts down the backend server, and the public `*.gradio.live` link will stop responding.

---

## Local Setup & Run

Requires Python 3.10+ and internet access on first run to download the public `lmms-lab/NLVR2` balanced Parquet splits (~680 MB) and pretrained `JUNJIE99/MMRet-large` weights (~855 MB).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# (Optional) Pre-download NLVR2 images and build/validate cache
python -m src.build_cache

# Launch the Gradio app (opens at http://127.0.0.1:7860)
python -m src.app
```

You can override where `data/` and `cache/` are stored by setting `IMAGESEARCH_ASSET_ROOT`:

```bash
export IMAGESEARCH_ASSET_ROOT=/path/to/persistent/assets
python -m src.app
```

---

## Running Unit Tests

```bash
pytest -v
```

---

## Project Structure

```text
.
├── main.ipynb           # Portable Google Colab launcher
├── README.md            # Setup, usage, and architecture notes
├── requirements.txt     # Tested Python dependencies
├── config.py            # Paths, model config, and retrieval constants
├── src/
│   ├── dataset.py       # NLVR2 Parquet downloader, deduplication, and gallery listing
│   ├── encoder.py       # Pretrained JUNJIE99/MMRet-large (CLIP ViT-L/14) encoder
│   ├── retrieval.py     # Multimodal fusion, FAISS IndexFlatIP, cache validation, MMR
│   ├── feedback.py      # L2 normalization and cumulative Rocchio feedback
│   ├── session.py       # Per-user isolated search, judgment, and bookmark state
│   ├── build_cache.py   # CLI utility to build/validate gallery cache
│   ├── icons/           # Monochrome SVG UI icons
│   └── app.py           # Gradio web interface (APCSearch Extended)
├── tests/               # Unit tests for fusion, Rocchio, MMR, cache, session, packaging
└── cache/               # Validated precomputed embeddings, FAISS index, metadata & manifest
```

---

## Retrieval Core, Dataset Attribution & Open-Source Components

- **Model:** Pretrained `JUNJIE99/MMRet-large` (CLIP ViT-L/14 architecture trained on MegaPairs for multimodal & composed retrieval; Zhou et al., *"MegaPairs: Massive Data Synthesis for Universal Multimodal Retrieval"*) loaded natively via HuggingFace `transformers` (`CLIPModel`, `CLIPProcessor`) without fine-tuning or custom remote code.
- **Vector Index:** `faiss-cpu` (`faiss.IndexFlatIP`) over L2-normalized `float32` 768-D embeddings (exact cosine similarity).
- **Dataset:** NLVR2 (*"A Corpus for Reasoning About Natural Language Grounded in Photographs"*, Alane Suhr, Stephanie Zhou, Ally Zhang, Iris Zhang, Huajun Bai, and Yoav Artzi, ACL 2019), accessed on demand from the public HuggingFace mirror [`lmms-lab/NLVR2`](https://huggingface.co/datasets/lmms-lab/NLVR2) (balanced `dev`, `test_public`, and `test_unseen` splits; ~6,720 unique deduplicated photographs). Used strictly for non-commercial academic coursework; **no raw dataset images are redistributed** in this repository or in the packaged archives (`data/` is excluded from Git, `apcsearch_code.zip`, and `24125060.zip`).
- **UI Framework:** `gradio`.

## AI Assistance Disclosure

The overall retrieval pipeline, model and dataset selection (`JUNJIE99/MMRet-large` and `NLVR2`), feature specifications, and iterative UI/UX design were conceived, directed, and refined by the author. AI coding assistants (Google Antigravity) were used in an advisory and implementation-support capacity — helping evaluate technical trade-offs, translate design specifications into modular Python/Gradio code, scaffold unit tests, debug Gradio/Colab environment quirks, and draft documentation. Every design choice, UI adjustment, and retrieval behavior was reviewed and validated through interactive testing on Colab and automated pytest checks.
