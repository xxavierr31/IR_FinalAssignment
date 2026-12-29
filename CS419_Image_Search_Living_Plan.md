# CS419 — Interactive Multimodal Image Search (`APCSearch Extended`)

**Implementation brief · v1.6 · December 28, 2026**  
**Deadline:** December 31, 2026, 11:59 PM (Vietnam time)  
**Owner:** Nguyễn Anh Khôi · 24125060

## 1. Goal and scope

Build a training-free image search engine using pretrained **`JUNJIE99/MMRet-large`** (CLIP ViT-L/14 fine-tuned on MegaPairs) and exact **FAISS**, with composed image–text queries and iterative relevance feedback over **NLVR2** (`lmms-lab/NLVR2`). Prioritize a reliable, polished interactive application over research experiments.

| Priority | Features |
|---|---|
| P0 — Core | Text, image and image + text search; adjustable **Modality Balance** (`λ`) centered on `MMRet-large` native fusion; result browsing; relevant/not-relevant judgments; Rocchio refinement; reset; reproducible launch |
| P1 — Distinguishing | **Broader Matches** MMR exploration drawer; Saved Collection bookmarks; reuse any result/bookmark as a reference image; fullscreen Zoom viewer |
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
│   ├── build_cache.py
│   ├── icons/          # monochrome SVG icons
│   └── app.py
├── scripts/
│   ├── dev.sh          # Colab CLI dev wrapper
│   └── package.py      # submission ZIP builder
├── tests/
├── data/               # downloaded/extracted automatically (gitignored, excluded from ZIP)
│   └── nlvr2/          # 6,720 unique deduplicated NLVR2 photographs
├── cache/
│   ├── embeddings.npy
│   ├── gallery.index
│   ├── metadata.json
│   └── manifest.json
└── CS419_Image_Search_Living_Plan.md
```

The `data/` and `cache/` directories may live within the project layout but should normally be ignored by Git. Include the validated cache in the final submission ZIP. Keep model weights, downloaded dataset, temporary files, environment files and credentials out of version control.

## 4. Retrieval core

| Component | Choice |
|---|---|
| Dataset | NLVR2 (`lmms-lab/NLVR2` balanced `dev`, `test_public`, `test_unseen` splits; 6,720 unique paired/clustered real-world photographs; Suhr et al., ACL 2019; non-commercial academic use, raw images never redistributed) |
| Encoder | `JUNJIE99/MMRet-large` (CLIP ViT-L/14 architecture trained on MegaPairs for multimodal & composed retrieval; loaded natively via `transformers.CLIPModel` with zero `trust_remote_code`) |
| Libraries | PyTorch, Transformers, HuggingFace Hub, PyArrow, NumPy, FAISS CPU, Gradio |
| Index | Exact FAISS `IndexFlatIP` over L2-normalized `float32` 768-D vectors |
| Similarity | Cosine similarity via inner product |
| Composition | Raw-norm weighted embedding fusion (`norm((1 - λ) · i_raw + λ · t_raw)`, matching `MMRet-large` native `encode_multimodal` at `λ = 0.50`) |
| Feedback | Cumulative Rocchio anchored on `q0` |
| Exploration | Maximal Marginal Relevance (MMR, `η = 0.7`) over ranks 41–120 |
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

For single-modality queries, encode and L2-normalize (`normalize=True`). For composed image + text queries, preserve `MMRet-large`'s raw projected feature vectors (`normalize=False`) before blending so the model's learned prompt-dependent norm balance (`||t_raw||` vs `||i_raw||`) is honored, then L2-normalize the fused vector:

```text
Text only:     q0 = norm(t)
Image only:    q0 = norm(i)
Image + text:  q0 = norm((1 - lambda) * i_raw + lambda * t_raw)
```

- Slider (**Modality Balance**): `lambda = 0.0` = image only, `lambda = 0.5` (default balance) = exact `MMRet-large` native `encode_multimodal(image, text)` (`norm(i_raw + t_raw)`), `lambda = 1.0` = text only.
- Ignore `lambda` when only one modality is supplied.
- Preserve the original `q0` for Rocchio feedback.
- Exclude the exact reference image from composed-query results when it is part of the gallery (and re-encode the gallery reference image with `normalize=False` for composed queries so its raw norm matches `MMRet-large`).
- Present composition as visual similarity plus textual guidance, not guaranteed pixel-level editing or strict instance preservation.

### Relevance feedback (P0)

Store one judgment per image ID: relevant, non-relevant or unjudged. Support changing or removing judgments.

```text
q_next = norm(alpha*q0 + beta*mean(positive_vectors)
                      - gamma*mean(negative_vectors))

alpha = 1.0, beta = 0.75, gamma = 0.15
```

- Use cumulative positive and negative centroids; skip an empty centroid term.
- Anchor every update on original `q0`, not the previous query; do not clip negative embedding dimensions.
- If normalization is degenerate, fall back to `q0`. No new judgments must not cause drift.
- Search FAISS after each update. Exclude all judged IDs from subsequent candidates in both panels; retrieve enough candidates to fill them (searching all 6,720 images is exact and instantaneous).
- Reset restores original `q0` and clears labels; a new query begins a new feedback session.
- Keep bookmarks independent of judgments.

### Exploratory feedback — Broader Matches (P1)

- Main panel: top 35 eligible results (`5×7` grid) ranked by cosine similarity.
- Exploration drawer (**Broader Matches**): select an initial batch of 6 diverse candidates from eligible ranks 41–120 via MMR (`eta = 0.7`), with **Load 6 More** pagination across the remaining pool:

```text
score(x) = eta*cos(q,x) - (1-eta)*max_{y in S} cos(x,y)
```

Choose the first candidate by query similarity when S is empty. Use deterministic tie-breaking. One-click Relevant selection inside the drawer saves feedback into the active session (applied when the user clicks Apply Refinement or Save Feedback); no duplicates or judged items in either pane. Return fewer results when exhausted.

MMR only selects exploratory candidates; it does not rerank the main results. This implements an exploration/exploitation design inspired by the RF lecture, not SVM-Active itself.

### Saved collection (P1)

Bookmark/unbookmark images, view the collection, and reuse a saved image as a new reference query (defaults to `Image` mode). Preserve saved images across query resets within the same session. Cross-session persistence and collection exports are optional.

### Sketch (P2)

Only add if core features work. Encode a raster sketch through the image encoder and optionally fuse with text. Treat it as category-level exploratory SBIR; plain dual-encoders may struggle with the sketch–photo domain gap.

## 6. Interface

Editorial monochrome Gradio 6 application (**`APCSearch Extended`**, browser tab title **`Visual Search -- 24125060`**, zero emojis, custom monochrome SVG icons in `src/icons/`):

- Google-style centered search stage with `Text | Image | Image + Text` segmented mode pills, single-row query bar, centered Reference Image upload with client-side 640px JPEG **Paste** button and conditional **Clear** button, and **Modality Balance** slider in composed mode.
- Auto-collapsing 1-line compact reference summary bar after Image/Composed searches (with **Change Image** / **Edit Image & Balance** toggle to re-expand).
- Instant `5×2` shimmer skeleton loading feedback on Search / Apply Refinement / Reset.
- Unified results toolbar swapping into a sticky **Refine Results** bar (which locks/dims the search bar while refining).
- Frozen floating bottom **Inspector** dock with left-aligned metadata (`Similarity to your search`), Thumbs Up / Thumbs Down (in Refine Mode), Bookmark toggle, fullscreen **Zoom** lightbox viewer, **Use as Reference**, and zero-reload colored outlines on rated grid thumbnails (green Relevant, red Not Relevant).
- Fixed right slide-in **Broader Matches** overlay drawer locking background scroll, sticky header & **Save Feedback** footer, one-click Relevant selection, and **Load 6 More** browsing through ranks 41–120.
- Strict per-user `gr.State` isolation across sessions.

## 7. Validation and packaging

### Acceptance checks

- [x] CLI wrapper synchronizes the current source and returns remote logs, or Git-pull fallback works. (`scripts/dev.sh` verified on Colab T4 session `cs419-dev`: atomic fresh-snapshot sync, hash-based pip install, streaming pytest/encoding logs, Gradio process restart & public URL capture.)
- [x] Cached gallery loads across runtime restarts without full re-encoding; mismatched cache is handled. (Verified via `tests/test_cache.py` and 6,720-image NLVR2 `tests/test_e2e_real_gallery.py` `loaded_cache` reload + index-only rebuild.)
- [x] Text, image and composed retrieval work; lambda endpoints match the corresponding single-modality search, and `lambda = 0.50` matches native `MMRet-large` `encode_multimodal` bit-for-bit. (Verified via `tests/test_retrieval.py` and `tests/test_e2e_real_gallery.py`.)
- [x] Invalid/empty input is handled. (Verified via `tests/test_retrieval.py`, `tests/test_feedback.py`, and UI validation in `src/app.py`.)
- [x] Positive-only, negative-only and mixed feedback work; reset/undo do not leave stale judgments. (Verified via `tests/test_feedback.py` and `tests/test_session.py`.)
- [x] Judged items are excluded; main and exploration panels are disjoint. (Verified via `tests/test_session.py` and `tests/test_e2e_real_gallery.py`.)
- [x] Bookmarks survive query resets and remain independent from judgments. (Verified via `tests/test_session.py` and `tests/test_e2e_real_gallery.py`.)
- [x] Session state is isolated. (Per-user `gr.State(value=None)` with lazy `SearchSession` initialization, verified via `tests/test_session.py`.)
- [ ] A few real queries demonstrate the UI and retrieval quality, including a realistic limitation. (Live Gradio app verified on Colab T4; user manual walkthrough & video recording remaining.)
- [ ] The submitted ZIP runs in a clean Colab runtime without private development dependencies. (`scripts/package.py` verified via `tests/test_package.py`; build `apcsearch_code.zip` with the new NLVR2 + `MMRet-large` cache, bundle alongside `main.ipynb`, `README.md`, report/slides, and video demo inside `24125060.zip`, and run a clean-runtime `main.ipynb` smoke test before final submission.)

Quantitative evaluation is optional: if time permits, do one small comparison of initial vs refined residual P@10 or text-only/image-only/fused P@5. Exclude judged items in residual evaluation and report the real results.

### Submission package

Create a ZIP from the tested source revision plus validated embeddings, index and metadata. Include `main.ipynb`, README, requirements and source files; exclude credentials, Git history, large dataset archives, model weights and development-only files.

The instructor opens `main.ipynb` in Colab and runs all cells. If the project is absent from the runtime, prompt for the submission ZIP once, extract it, install dependencies, obtain missing public dataset/model assets, validate the cache and launch Gradio. First run requires internet access for missing assets. **No Colab CLI, private GitHub access or personal Drive mount may be required.**

Document this workflow in README and test the exact final ZIP from a fresh runtime. Submit the video demo and short report or slide deck separately as required. Disclose actual AI assistance (Claude, ChatGPT, coding agent as applicable), retrieval model, libraries and dataset.

## 8. Milestones

| Date | Target | Status |
|---|---|---|
| Dec 27 | Remote execution and source sync; small model test; gallery cache; basic retrieval | Done |
| Dec 28 | Composition, Rocchio, Gradio search UI; migrated to `MMRet-large` + NLVR2 + raw-norm fusion | Done |
| Dec 29 | Exploration, saved collection, testing and polish; sketch only if stable | Core P1, UI polish & 17/17 tests done; optional sketch/eval open |
| Dec 30 | Manual validation, clean-runtime packaging, video demo | Ready to build `apcsearch_code.zip`, run clean-runtime `main.ipynb` test & record demo |
| Dec 31 | Final README, report/slides and submission | `README.md` & `main.ipynb` updated; report/slides & final submission next |

Drop optional experiments and sketch first if behind. Keep the plan updated with actual decisions, test results and completed milestones.

**Implementation log (Dec 27–28, 2026):**
- **Initial baseline (Dec 27):** Built full pipeline, `scripts/dev.sh`, `scripts/package.py`, `main.ipynb`, and `APCSearch Extended` Gradio 6 UI on `openai/clip-vit-large-patch14` + COCO `val2017` (5,000 images); iterated extensively on light/dark UX, floating Inspector, Zoom lightbox, Broader Matches drawer, shimmer skeletons, and client-side clipboard paste.
- **Model & dataset upgrade (Dec 28):**
  - Switched encoder to **`JUNJIE99/MMRet-large`** (CLIP ViT-L/14 trained on MegaPairs, 855 MB fp16 safetensors, 768-D). Verified 100% native loading via `transformers.CLIPModel.from_pretrained("JUNJIE99/MMRet-large")` with zero missing/unexpected keys and no `trust_remote_code` (which avoids a `transformers 5.24.1` `position_ids` CUDA bug in the HF custom script).
  - Switched gallery dataset to **`lmms-lab/NLVR2`** (4 pinned balanced Parquet files, ~680 MB total, ungated), extracting **6,720 unique deduplicated real-world photographs** (0 unreadable) into `data/nlvr2/` for stronger visual-cluster diversity in composed image retrieval and relevance feedback. Encoded all 6,720 images in 173.7 s on Colab T4 and pulled validated `cache/` locally.
  - Upgraded composed query fusion to **`norm((1 - λ) · i_raw + λ · t_raw)`** (using raw unnormalized `MMRet-large` features where `||i_raw|| ≈ 1.25` and `||t_raw|| ≈ 4.4–13.7`), so `λ = 0.5` reproduces `MMRet-large`'s native `encode_multimodal` bit-for-bit and the **Modality Balance** slider smoothly adjusts around `MMRet`'s learned balance.
- **Fixes discovered on Colab:**
  - macOS `colab` CLI needed `SSL_CERT_FILE=/etc/ssl/cert.pem` (auto-set in `scripts/dev.sh`).
  - `transformers` 5.x `SizeDict` normalized to plain JSON dict with `None` keys stripped for cross-version manifest compatibility.
  - Gradio 6 `gr.State` initialized with `value=None` + lazy `SearchSession()` instantiation to avoid dataclass-type `asdict()` errors.
- **Verification:** 17/17 pytest tests pass on Colab (unit tests + 6,720-image NLVR2 `MMRet-large` real-gallery E2E test verifying native `lam=0.50` fusion + Gradio `build_demo`), and live Gradio app launched cleanly via `./scripts/dev.sh launch`.
