# CS419 — Interactive Multimodal Image Search

**Implementation brief · v1.5 · December 27, 2026**  
**Deadline:** December 31, 2026, 11:59 PM (Vietnam time)  
**Owner:** Nguyễn Anh Khôi · 24125060

## 1. Goal and scope

Build a training-free image search engine using pretrained CLIP and FAISS, with composed image–text queries and iterative relevance feedback. Prioritize a reliable, polished interactive application over research experiments.

| Priority | Features |
|---|---|
| P0 — Core | Text, image and image + text search; adjustable modality balance; result browsing; relevant/non-relevant judgments; Rocchio refinement; reset; reproducible launch |
| P1 — Distinguishing | MMR exploration panel; bookmark collection; reuse a result as a reference image |
| P2 — Optional | Sketch and sketch + text search; one small quantitative evaluation if time permits |
| Out of scope | Video retrieval, model training, VLM/cross-encoder reranking, accounts and databases |

The assignment requires source code with setup/run instructions, a video demo, and a short report OR slides disclosing AI tools and the retrieval core. Formal benchmarks and ablations are not required.

## 2. Development workflow

- **Local repository:** sole source-code workspace; the coding agent edits files and manages Git. GitHub is for version control and milestone backups, not a mandatory step before each test.
- **Colab CLI:** execute full tests and launch the app remotely from the local terminal. The student handles CLI installation and authentication; assume the CLI is available. Verify connectivity, multi-file execution and Gradio launch before relying on it.
- **Colab Pro:** GPU inference, gallery encoding, end-to-end testing, and running Gradio.
- **Google Drive:** persistent dataset, index, vectors and generated outputs. No manual source-file transfers.
- **Fallback:** if the CLI workflow is unreliable, use a thin Colab notebook that pulls the current GitHub revision and launches the same modules. Do not maintain two separate implementations.

Implement a simple development wrapper (e.g. `scripts/dev.sh` or Python equivalent) to:

1. Reuse a named Colab session and its persistent asset root.
2. Synchronize the current source tree, including uncommitted edits, by uploading a small source-only archive. Do not assume execution of an individual script transfers its imports. Exclude dataset, cache, secrets, model weights, `.git`, and virtual environments; use a fresh remote source snapshot to avoid stale files.
3. Install dependencies on first setup or when requirements change.
4. Run tests or launch the app remotely, returning errors, logs and the Gradio URL. Stop the previous app before relaunching in a fresh Python process; reuse the GPU session.
5. Provide a way to stop the app and package the final project. Stop on failed synchronization or setup rather than run stale code.

Keep source and asset roots independently configurable (e.g. `IMAGESEARCH_ASSET_ROOT`). The default asset root is the project directory; development uses a persistent Drive root. Use project-relative paths, never hard-coded personal paths or credentials.

## 3. Project structure

```text
CS419-ImageSearch/
├── main.ipynb          # portable instructor launcher
├── README.md          # setup and run instructions
├── requirements.txt   # tested dependency versions
├── config.py
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── encoder.py
│   ├── retrieval.py
│   ├── feedback.py
│   ├── session.py
│   └── app.py
├── scripts/
│   └── dev.sh         # CLI wrapper (or Python equivalent)
├── tests/
├── data/              # downloaded/located automatically
│   ├── val2017/
│   └── annotations/   # optional for evaluation
├── cache/
│   ├── embeddings.npy
│   ├── gallery.index
│   ├── metadata.json
│   └── manifest.json
└── PLAN.md
```

The `data/` and `cache/` directories may live within the project layout but should normally be ignored by Git. Include the validated cache in the final submission ZIP. Keep model weights, downloaded dataset, temporary files, environment files and credentials out of version control.

## 4. Retrieval core

| Component | Choice |
|---|---|
| Dataset | COCO val2017, 5,000 images |
| Encoder | CLIP ViT-L/14; ViT-B/16 fallback if needed |
| Libraries | PyTorch, Transformers or OpenCLIP (choose one), NumPy, FAISS CPU, Gradio |
| Index | Exact FAISS IndexFlatIP over normalized float32 vectors |
| Similarity | Cosine similarity via inner product |
| Composition | Weighted embedding fusion |
| Feedback | Rocchio |
| Exploration | Maximal Marginal Relevance (MMR) |
| Training / reranking | None |

### Gallery preprocessing

1. Download or locate gallery images.
2. Batch-encode them with CLIP's image encoder and L2-normalize the vectors.
3. Save the float32 embedding matrix, FAISS index, and a stable row-to-image-ID/relative-path mapping.
4. Save a cache manifest containing model ID/revision, preprocessing settings, embedding dimension, gallery IDs/order and cache version.

Test the model on a small subset (100–200 images) before full encoding. Freeze the model and preprocessing after verifying compatibility and retrieval quality. Changing the model requires re-encoding the gallery; never mix model variants.

Validate cache compatibility on load. If only the FAISS index is missing or incompatible, rebuild it from valid cached vectors; re-encode only if vectors are invalid or missing. GPU is preferred; CPU fallback must use the same model.

### Online pipeline

```text
Text / reference image
    → CLIP encoders
    → normalized query fusion
    → FAISS cosine search
    → top results + optional exploration panel
    → user relevance judgments
    → Rocchio update
    → re-search the same FAISS index
```

No new gallery inference or additional VLM is required for a feedback round.

## 5. Feature specifications

### Multimodal search (P0)

Independently normalize text embedding `t` and image embedding `i`.

```text
Text only:     q0 = norm(t)
Image only:    q0 = norm(i)
Image + text:  q0 = norm((1-lambda)*i + lambda*t)
```

- Slider: lambda 0 = image only, 1 = text only; default 0.5.
- Disable/ignore weighting when only one modality is supplied.
- Preserve the original q0 for feedback.
- Exclude the exact reference image from composed-query results when it is part of the gallery.
- Present composition as visual similarity plus textual guidance, not guaranteed relative editing or instance preservation.

### Relevance feedback (P0)

Store one judgment per image ID: relevant, non-relevant or unjudged. Support changing or undoing judgments.

```text
q_next = norm(alpha*q0 + beta*mean(positive_vectors)
                      - gamma*mean(negative_vectors))

alpha = 1.0, beta = 0.75, gamma = 0.15
```

- Use cumulative positive and negative centroids; skip an empty centroid term.
- Anchor every update on original q0, not the previous query; do not clip negative embedding dimensions.
- If normalization is degenerate, fall back to q0. No new judgments must not cause drift.
- Search FAISS after each update. Exclude all judged IDs from subsequent candidates in both panels; retrieve enough candidates to fill them (searching all 5,000 is acceptable).
- Reset restores original q0 and clears labels; a new query begins a new feedback session.
- Keep bookmarks independent of judgments.

### Exploratory feedback (P1)

- Main panel: top 10 eligible results ranked by cosine similarity.
- Exploration panel: select up to 6 diverse candidates from eligible ranks 11–60.
- Apply MMR with relevance weight eta = 0.7:

```text
score(x) = eta*cos(q,x) - (1-eta)*max_{y in S} cos(x,y)
```

Choose the first candidate by query similarity when S is empty. Use deterministic tie-breaking. Both panes support judgments; no duplicates or judged items in either pane. Return fewer results when exhausted.

MMR only selects exploratory candidates; it does not rerank the main results. This implements an exploration/exploitation design inspired by the RF lecture, not SVM-Active itself.

### Saved collection (P1)

Bookmark/unbookmark images, view the collection, and reuse a saved image as a new reference query. Preserve saved images across query resets within the same session. Cross-session persistence and collection exports are optional.

### Sketch (P2)

Only add if core features work. Encode a raster sketch through CLIP's image encoder and optionally fuse with text. Treat it as category-level exploratory SBIR; plain CLIP may struggle with the sketch–photo domain gap.

## 6. Interface

Build a clean Gradio application with:

- Text input, reference image upload/selection and modality slider.
- Search action, query/feedback status and round indicator.
- Main results gallery and optional collapsible exploration gallery.
- Relevant, non-relevant, undo and bookmark actions for selected images.
- Refine, reset and saved-collection controls.
- Clear loading, empty and error states.

Keep query state, judgments and bookmarks isolated per user session. Reuse the query image rather than requiring repeated uploads. Use a selected-image action panel if inline gallery controls are difficult to implement; avoid overengineering the frontend.

## 7. Validation and packaging

### Acceptance checks

- [x] CLI wrapper synchronizes the current source and returns remote logs, or Git-pull fallback works. (`scripts/dev.sh` verified on Colab T4 session `cs419-dev`: atomic fresh-snapshot sync, hash-based pip install, streaming pytest/encoding logs, Gradio process restart & public URL capture.)
- [x] Cached gallery loads across runtime restarts without full re-encoding; mismatched cache is handled. (Verified via `tests/test_cache.py` and 5,000-image `tests/test_e2e_real_gallery.py` `loaded_cache` reload + index-only rebuild.)
- [x] Text, image and composed retrieval work; lambda endpoints match the corresponding single-modality search. (Verified via `tests/test_retrieval.py` and `tests/test_e2e_real_gallery.py`.)
- [x] Invalid/empty input is handled. (Verified via `tests/test_retrieval.py`, `tests/test_feedback.py`, and UI validation in `src/app.py`.)
- [x] Positive-only, negative-only and mixed feedback work; reset/undo do not leave stale judgments. (Verified via `tests/test_feedback.py` and `tests/test_session.py`.)
- [x] Judged items are excluded; main and exploration panels are disjoint. (Verified via `tests/test_session.py` and `tests/test_e2e_real_gallery.py`.)
- [x] Bookmarks survive query resets and remain independent from judgments. (Verified via `tests/test_session.py` and `tests/test_e2e_real_gallery.py`.)
- [x] Session state is isolated. (Per-user `gr.State(value=None)` with lazy `SearchSession` initialization, verified via `tests/test_session.py`.)
- [ ] A few real queries demonstrate the UI and retrieval quality, including a realistic limitation. (Live Gradio app verified on Colab T4; user manual walkthrough & video recording remaining.)
- [ ] The submitted ZIP runs in a clean Colab runtime without private development dependencies. (`24125060.zip` built and structure-verified at 25.8 MB; clean-runtime notebook smoke test remaining before final submission.)

Quantitative evaluation is optional: if time permits, do one small comparison of initial vs refined residual P@10 or text-only/image-only/fused P@5. Exclude judged items in residual evaluation and report the real results.

### Submission package

Create a ZIP from the tested source revision plus validated embeddings, index and metadata. Include `main.ipynb`, README, requirements and source files; exclude credentials, Git history, large dataset archives, model weights and development-only files.

The instructor opens `main.ipynb` in Colab and runs all cells. If the project is absent from the runtime, prompt for the submission ZIP once, extract it, install dependencies, obtain missing public dataset/model assets, validate the cache and launch Gradio. First run requires internet access for missing assets. **No Colab CLI, private GitHub access or personal Drive mount may be required.**

Document this workflow in README and test the exact final ZIP from a fresh runtime. Submit the video demo and short report or slide deck separately as required. Disclose actual AI assistance (Claude, ChatGPT, coding agent as applicable), retrieval model, libraries and dataset.

## 8. Milestones

| Date | Target | Status |
|---|---|---|
| Dec 27 | Remote execution and source sync; small model test; gallery cache; basic retrieval | Done |
| Dec 28 | Composition, Rocchio, Gradio search UI | Done (ahead of schedule on Dec 27) |
| Dec 29 | Exploration, saved collection, testing and polish; sketch only if stable | Core P1 & 17/17 tests done; optional sketch/polish open |
| Dec 30 | Manual validation, clean-runtime packaging, video demo | Packaging built (`24125060.zip`); clean-runtime test & video demo next |
| Dec 31 | Final README, report/slides and submission | `README.md` & `main.ipynb` drafted; report/slides & final submission next |

Drop optional experiments and sketch first if behind. Keep the plan updated with actual decisions, test results and completed milestones.

**Implementation log (Dec 27, 2026):**
- **Stack frozen:** `transformers` (`openai/clip-vit-large-patch14`, 768-D L2-normalized float32 embeddings, fp16 autocast on CUDA), `faiss-cpu` (`IndexFlatIP`), `gradio` (tested on Colab Python 3.13.18, PyTorch 2.14.1+cu130, Transformers 5.24.1, Gradio 6.33.1, Tesla T4 GPU).
- **Subset & full gallery encoding:** 150-image subset check completed in 10.3s; full 5,000-image COCO `val2017` gallery encoded in 96.1s and validated cache pulled locally (`cache/`, ~30 MB uncompressed, 25.8 MB zipped with source in `24125060.zip`).
- **Fixes discovered on Colab:**
  - macOS `colab` CLI needed `SSL_CERT_FILE=/etc/ssl/cert.pem` (auto-set in `scripts/dev.sh`).
  - `transformers` 5.x `SizeDict` normalized to plain JSON dict with `None` keys stripped for cross-version manifest compatibility.
  - Gradio 6 `gr.State` initialized with `value=None` + lazy `SearchSession()` instantiation to avoid dataclass-type `asdict()` errors.
- **Verification:** 17/17 pytest tests pass on Colab (unit tests + 5,000-image real-gallery E2E test + Gradio `build_demo`), and live Gradio app launched cleanly via `./scripts/dev.sh launch`.
