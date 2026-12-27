# CS419 — Interactive Multimodal Image Search

**Author:** Nguyễn Anh Khôi (`24125060`)  
**Course:** CS419 — Information Retrieval

A training-free interactive multimodal image search engine built with pretrained **CLIP (`openai/clip-vit-large-patch14`)**, exact **FAISS (`IndexFlatIP`)** cosine retrieval over **COCO `val2017`** (5,000 images), composed image–text queries, cumulative **Rocchio** relevance feedback, **Maximal Marginal Relevance (MMR)** exploration, and a per-session Saved Collection in **Gradio**.

---

## Features

- **Multimodal Retrieval (P0):**
  - Text-only search (`q0 = norm(t)`), image-only search (`q0 = norm(i)`), and composed image + text search (`q0 = norm((1 - λ) · i + λ · t)` with independently L2-normalized embeddings).
  - Adjustable modality balance slider (`λ ∈ [0, 1]`, default `0.5`; ignored when only one modality is supplied).
  - Automatically excludes the exact reference image in composed queries when reusing a gallery image.
  - Note: Composed retrieval blends visual similarity with textual guidance rather than guaranteeing exact relative editing or instance preservation.
- **Iterative Relevance Feedback (P0):**
  - Mark any result from either panel as **Relevant (+)** or **Non-Relevant (-)**, switch labels, or **Undo**.
  - Cumulative **Rocchio** query update anchored strictly on the original query `q0`:
    `q_next = norm(1.0 * q0 + 0.75 * mean(pos) - 0.15 * mean(neg))`
    (skips empty centroid terms, preserves negative dimensions, falls back to `q0` if degenerate, and excludes all judged IDs from subsequent rounds).
  - **Reset Feedback** restores `q0` and clears judgments without losing bookmarks.
- **MMR Exploration Panel (P1):**
  - Main panel displays the top 10 eligible images ranked by cosine similarity.
  - Collapsible exploration panel selects up to 6 diverse candidates from eligible ranks 11–60 via **MMR** (`η = 0.7`, deterministic tie-breaking), strictly disjoint from the main panel and judged items.
- **Saved Collection & Query Reuse (P1):**
  - Bookmark/unbookmark images independently of relevance judgments.
  - Bookmarks persist across feedback resets and new queries within a session.
  - Reuse any result or bookmarked image as a reference image with one click.
- **Per-User Session Isolation:** All query vectors, judgments, selections, and bookmarks are isolated per Gradio session via `gr.State`.

---

## Quick Start (Google Colab — Recommended)

No Colab CLI, private GitHub access, or Google Drive mount is required.

1. Open `main.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Optionally enable a GPU runtime (`Runtime → Change runtime type → T4 GPU`; CPU fallback uses the same CLIP model and bundled cache).
3. Click **`Runtime → Run all`**.
4. When prompted in Cell 1, upload the submission ZIP (`24125060.zip`).
5. The notebook extracts the project, installs `requirements.txt`, downloads public COCO `val2017` images if absent, validates the bundled `cache/` (skipping re-encoding), and launches the Gradio web app.

---

## Local Setup & Run

Requires Python 3.10+ and internet access on first run to download public COCO `val2017` images (~815 MB) and pretrained CLIP weights (`openai/clip-vit-large-patch14`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# (Optional) Pre-download COCO val2017 and build/validate cache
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
│   ├── dataset.py       # COCO val2017 downloader and deterministic gallery listing
│   ├── encoder.py       # Pretrained CLIP ViT-L/14 image & text encoder
│   ├── retrieval.py     # Multimodal fusion, FAISS IndexFlatIP, cache validation, MMR
│   ├── feedback.py      # L2 normalization and cumulative Rocchio feedback
│   ├── session.py       # Per-user isolated search, judgment, and bookmark state
│   ├── build_cache.py   # CLI utility to build/validate gallery cache
│   └── app.py           # Gradio web interface
├── tests/               # Unit tests for fusion, Rocchio, MMR, cache, session, packaging
└── cache/               # Validated precomputed embeddings, FAISS index, metadata & manifest
```

---

## Retrieval Core & Open-Source Components

- **Model:** Pretrained OpenAI CLIP ViT-L/14 (`openai/clip-vit-large-patch14`) via HuggingFace `transformers` (`CLIPModel`, `CLIPProcessor`), used strictly zero-shot without fine-tuning.
- **Vector Index:** `faiss-cpu` (`faiss.IndexFlatIP`) over L2-normalized `float32` 768-D embeddings (exact cosine similarity).
- **Dataset:** Microsoft COCO `val2017` (5,000 validation images).
- **UI Framework:** `gradio`.

## AI Assistance Disclosure

AI coding assistants were used during planning and implementation (designing the architecture, writing modular Python/Gradio code, unit tests, and documentation), with all retrieval logic, cache validation, and remote Colab execution verified via automated tests and interactive runs.
