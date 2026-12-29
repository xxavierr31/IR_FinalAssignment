# APCSearch Extended — Report Revision Instructions

## Objective

Revise the existing LaTeX report into a concise, submission-ready course project report. The assignment requires source code with setup instructions, a video demonstration, and a **short report or slide deck** describing the system, its usage, the retrieval core, and AI tools used.

The current report is technically strong but repeats some descriptions and provides more interface and deployment detail than necessary. Target **3–4 pages (approximately 1,400–1,650 words)** rather than five pages, without sacrificing the technical substance. This is a documentation revision, not a request to change the implemented system.

## 1. Preserve the technical contributions

Retain these key design choices in the methodology, with their formulas, parameter values, and a brief motivation for each:

- **MMRet-Large multimodal retrieval:** text, image and composed image–text queries over the 6,720-image NLVR2 gallery; exact cosine similarity using FAISS IndexFlatIP and cached normalized embeddings.
- **Raw-norm fusion:** blend raw projected image and text embeddings before normalization. Explain the modality balance slider and why fusion differs from interpolation of independently normalized vectors. Verify the claim that the default matches native MMRet-Large encoding.
- **Calibrated, anchored Rocchio:** cumulative positive/negative feedback anchored to the original query, with cross-modal score-spread calibration. Briefly explain the motivation and define the calibration statistic accurately according to the code. Preserve the implemented coefficients and handling of empty feedback sets if necessary to understand the formula.
- **MMR exploration:** diverse unjudged candidates from ranks 41–120, with batches of six and the implemented MMR weighting. Explain why the exploration panel complements exploitation of the main results and how its feedback contributes to Rocchio. Clarify that MMR is for the auxiliary panel, not neural reranking of the main retrieval results.

Integrate the motivations for changes from the original CLIP + COCO baseline into these discussions. A short sentence explaining the migration to MMRet-Large + NLVR2 is enough; do not add a chronological development history or a standalone baseline-comparison section. Do not claim empirical improvements that were not measured.

## 2. Simplify the report structure

### 1. System Overview and Architecture

- Replace the generic two-paragraph introduction with one concise paragraph describing the system's purpose and distinguishing features.
- Condense the capabilities table or replace it with a short list. Avoid repeating algorithm details that appear in methodology.
- Keep a compact technology-stack table: model, gallery, FAISS index and Gradio interface. Group supporting Python libraries if useful.
- Retain the architecture diagram, showing offline cache preparation and the interactive online search/feedback loop. Avoid repeating the same resource statistics in both the diagram and prose.

### 2. Retrieval Methodology

- Retain the three equations and concise explanations for fusion, Rocchio and MMR.
- State that each query or feedback round uses exact gallery retrieval; no trainable components are fitted during project development and no neural reranker is used.
- Describe only interface behavior essential to understanding the algorithms. Explain judgment filtering and positive retention once, according to the implementation.
- Clarify that feedback is scoped to the current query/session as implemented, not persistent learning across unrelated queries.

### 3. Usage, Setup, Performance and Limitations

Reduce the user guide to roughly four steps:

1. Select a query mode, provide text and/or a reference image, optionally adjust modality balance, and search.
2. Browse and inspect results; optionally save images or reuse them as references.
3. Enter refinement mode, judge results and apply feedback; use Reset to return to the initial query.
4. Explore diverse broader matches and submit additional positive feedback.

Do not describe every button, styling choice, keyboard shortcut, panel animation or internal UI state. The video demo and README already serve that purpose.

Summarize deployment in one short paragraph or a small two-option list:
- **Recommended Colab route:** open the supplied notebook, run all cells, upload the bundled code/cache ZIP when prompted, let the notebook download required assets and launch the application. No private GitHub access, Drive mount or Colab CLI required by the instructor.
- **Local route:** extract the project, install dependencies and launch using the README instructions.

Verify archive contents and first-run requirements. Keep detailed commands and troubleshooting in the README rather than duplicating them in the report.

Keep a small operational performance table, using verified measurements (gallery size, offline indexing time and hardware, cache/bundle size, exact FAISS search latency). Distinguish precomputed indexing from normal runtime. Avoid repeating dataset/model download sizes throughout the report or presenting variable download times as guarantees.

Condense limitations into approximately three short bullets: compositional/attribute reasoning limitations, coverage of the fixed gallery (retrieval is not generative image editing), and session-scoped state.

### 4. AI Disclosure and References

- Keep the AI disclosure concise but complete.
- Summarize author decisions and oversight in one sentence; do not claim checks that were not actually performed.
- Retain the citations needed for the actual model, dataset, FAISS, Rocchio, MMR and other referenced components.

## 3. Correct and verify these specific points

- Replace “two-stage architecture” with **offline–online architecture** or “single-stage retrieval with offline indexing.” An auxiliary MMR panel does not make the main search a retrieve-and-rerank pipeline.
- Describe the 6,720 images as a **subset of NLVR2, whose images also underpin the CIRR dataset**, not as the official CIRR benchmark gallery.
- Fix the architecture diagram's implication that both panes accept positive and negative votes: the main pane supports both, while the MMR panel supports positive-only voting (verify against the final UI).
- Clearly label the reported sub-millisecond value as **FAISS vector-search latency only**, excluding model inference and UI overhead.
- Check that exact parameter values, equations, normalization, score-spread calibration and feedback scope/retention match the final implementation. Do not invent missing technical details.
- Cross-check which files and caches appear in the outer submission ZIP and inner code ZIP; reconcile any inconsistent descriptions.
- Avoid overstating guarantees about isolation, improvement in relevance, or reproducibility beyond what was implemented or tested.

## 4. Scope and completion checklist

- [ ] Revise the existing report source and recompile the PDF.
- [ ] Preserve the title, author information, references, and existing visual identity.
- [ ] Keep the architecture diagram legible and correct.
- [ ] Retain all three core algorithm equations and their motivations.
- [ ] Remove repetitive text and excessive UI/setup details.
- [ ] Verify implementation-specific claims against the repository and measured results.
- [ ] Include accurate AI disclosure.
- [ ] Check the rendered PDF for layout, awkward page breaks and readability.
- [ ] Aim for 3–4 pages; prioritize readability over forcing a strict page count.

**Out of scope:** new features, model changes, retraining, formal benchmark evaluations, ablation studies, CLIP comparisons, additional retrieval metrics, or changes to the submission workflow. The assignment does not require these; the existing measured operational profile and qualitative video demonstration are sufficient to communicate the system.
