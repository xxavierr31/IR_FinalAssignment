"""Gradio interactive UI for CS419 Multimodal Image Search.

Features:
- P0: Text, image, and composed image+text search with adjustable modality slider (lambda);
      relevance feedback (Relevant / Non-Relevant / Undo) with cumulative Rocchio refinement;
      Reset to original query.
- P1: Collapsible MMR Exploration panel (up to 6 diverse candidates from ranks 11-60);
      Saved Collection (bookmarks independent of judgments, preserved across resets);
      Reuse any result or saved image as a new reference query.
- Per-user session isolation via gr.State.
"""

from __future__ import annotations

import argparse
import threading
from pathlib import Path

import gradio as gr
from PIL import Image

from config import (
    COCO_VAL2017_EXPECTED_COUNT,
    MODEL_CONFIG,
    RETRIEVAL_CONFIG,
    get_asset_root,
    get_cache_dir,
    get_data_dir,
)
from src.dataset import ensure_coco_val2017
from src.encoder import CLIPEncoder
from src.retrieval import GalleryIndex, SearchResult
from src.session import SearchSession


class SearchEngineService:
    """Thread-safe shared read-only inference & index service."""

    def __init__(
        self,
        encoder: CLIPEncoder,
        gallery: GalleryIndex,
    ) -> None:
        self.encoder = encoder
        self.gallery = gallery
        self._encode_lock = threading.Lock()

    def encode_text(self, text: str):
        with self._encode_lock:
            return self.encoder.encode_text(text)

    def encode_image(self, image: Image.Image):
        with self._encode_lock:
            return self.encoder.encode_image(image)


def _ensure_session(session: SearchSession | None) -> SearchSession:
    return session if session is not None else SearchSession()


def _format_caption(
    rank_label: str,
    result: SearchResult,
) -> str:
    return f"{rank_label} · cos {result.score:.3f} · {result.image_id}"


def _gallery_items(
    results: list[SearchResult],
    gallery: GalleryIndex,
    prefix: str,
) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for idx, res in enumerate(results, 1):
        img_path = gallery.get_image_path(res.image_id)
        items.append((str(img_path), _format_caption(f"{prefix}{idx}", res)))
    return items


def _bookmark_gallery_items(
    gallery: GalleryIndex,
    session: SearchSession,
) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for idx, img_id in enumerate(session.bookmarks, 1):
        if gallery.has_image(img_id):
            img_path = gallery.get_image_path(img_id)
            items.append((str(img_path), f"Saved #{idx} · {img_id}"))
    return items


def _status_markdown(session: SearchSession, gallery: GalleryIndex, model_id: str) -> str:
    pos_cnt, neg_cnt = session.judgment_counts()
    pending = " · **Unapplied feedback — click Refine Search**" if session.has_pending_judgments() else ""
    mode = session.query_mode or "idle"
    return (
        f"**Status:** {session.status_message}\n\n"
        f"**Mode:** `{mode}` · **Round:** `{session.round_num}` · "
        f"**Judgments:** `+{pos_cnt} / -{neg_cnt}`{pending} · "
        f"**Saved:** `{len(session.bookmarks)}` · "
        f"**Gallery:** `{len(gallery)} images` (`{model_id}`)"
    )


def _feedback_queue_markdown(session: SearchSession) -> str:
    pos_ids = [img_id for img_id, lbl in session.judgments.items() if lbl == "relevant"]
    neg_ids = [img_id for img_id, lbl in session.judgments.items() if lbl == "non_relevant"]

    if not pos_ids and not neg_ids:
        return (
            "#### Feedback Queue (Round "
            f"{session.round_num})\n"
            "_No images judged yet. Click an image, mark **Relevant (+)** or **Non-Relevant (-)**, "
            "then click **Refine Search**._"
        )

    pos_str = ", ".join(f"`{i}`" for i in pos_ids) if pos_ids else "_none_"
    neg_str = ", ".join(f"`{i}`" for i in neg_ids) if neg_ids else "_none_"
    pending_note = (
        "🔔 **Ready to refine** — click **Refine Search** to apply."
        if session.has_pending_judgments()
        else "✓ Applied in current round."
    )
    return (
        f"#### Feedback Queue (Round {session.round_num})\n"
        f"- ✅ **Relevant ({len(pos_ids)}):** {pos_str}\n"
        f"- ❌ **Non-Relevant ({len(neg_ids)}):** {neg_str}\n\n"
        f"{pending_note}"
    )


def _refine_button_update(session: SearchSession):
    pos_cnt, neg_cnt = session.judgment_counts()
    if session.has_pending_judgments():
        return gr.update(
            value=f"Refine Search (+{pos_cnt} / -{neg_cnt})",
            variant="primary",
        )
    return gr.update(
        value="Refine Search (Rocchio)",
        variant="secondary",
    )


def _selected_panel_outputs(
    session: SearchSession,
    gallery: GalleryIndex,
) -> tuple[str | None, str]:
    img_id = session.selected_image_id
    if not img_id or not gallery.has_image(img_id):
        return (
            None,
            "_Click any image in Main Results, Exploration Panel, or Saved Collection to inspect and judge it._",
        )

    img_path = str(gallery.get_image_path(img_id))
    j = session.judgments.get(img_id)
    if j == "relevant":
        j_badge = "✅ **RELEVANT (+)**"
    elif j == "non_relevant":
        j_badge = "❌ **NON-RELEVANT (-)**"
    else:
        j_badge = "⬜ Unjudged"

    bm_badge = "⭐ **Bookmarked**" if session.is_bookmarked(img_id) else "Not bookmarked"

    score_info = ""
    for rank, r in enumerate(session.main_results, 1):
        if r.image_id == img_id:
            score_info = f"Main Rank `#{rank}` · cos = `{r.score:.4f}`"
            break
    if not score_info:
        for rank, r in enumerate(session.explore_results, 1):
            if r.image_id == img_id:
                score_info = f"Exploration `E{rank}` · cos = `{r.score:.4f}`"
                break
    if not score_info:
        score_info = "From Saved Collection"

    info = (
        f"**Image ID:** `{img_id}`  \n"
        f"**Source:** {score_info}  \n"
        f"**Judgment:** {j_badge}  \n"
        f"**Bookmark:** {bm_badge}"
    )
    return img_path, info


def build_demo(service: SearchEngineService) -> gr.Blocks:
    gallery = service.gallery
    model_id = service.encoder.model_id

    def render_full(session: SearchSession, ref_id: str | None):
        """Full UI refresh (only used when search results actually change)."""
        main_items = _gallery_items(session.main_results, gallery, prefix="#")
        explore_items = _gallery_items(session.explore_results, gallery, prefix="E")
        bm_items = _bookmark_gallery_items(gallery, session)
        sel_img, sel_info = _selected_panel_outputs(session, gallery)
        status = _status_markdown(session, gallery, model_id)
        queue_md = _feedback_queue_markdown(session)
        refine_upd = _refine_button_update(session)
        ref_badge = (
            f"Reference gallery ID: `{ref_id}` (excluded in composed search)"
            if ref_id
            else "No gallery reference ID active (uploaded images are searched as-is)."
        )
        return (
            session,
            ref_id,
            status,
            main_items,
            explore_items,
            bm_items,
            sel_img,
            sel_info,
            queue_md,
            refine_upd,
            ref_badge,
        )

    def on_search(
        text_query: str,
        ref_image: Image.Image | None,
        lam: float,
        session: SearchSession | None,
        ref_id: str | None,
    ):
        session = _ensure_session(session)
        text_clean = (text_query or "").strip()
        if not text_clean and ref_image is None:
            session.status_message = (
                "Error: Please enter a text query, upload a reference image, or both."
            )
            gr.Warning("Enter a text query or upload a reference image first.")
            return render_full(session, ref_id)

        try:
            text_vec = service.encode_text(text_clean) if text_clean else None
            image_vec = None
            active_ref_id = None
            if ref_image is not None:
                if ref_id and gallery.has_image(ref_id):
                    image_vec = gallery.get_vector(ref_id)
                    active_ref_id = ref_id
                else:
                    image_vec = service.encode_image(ref_image)

            session.start_query(
                gallery=gallery,
                text_vec=text_vec,
                image_vec=image_vec,
                lam=float(lam),
                query_text=text_clean,
                query_image_id=active_ref_id,
            )
        except Exception as exc:
            session.status_message = f"Search error: {exc}"
            gr.Warning(f"Search error: {exc}")

        return render_full(session, ref_id)

    def on_ref_image_upload(ref_image: Image.Image | None, ref_id: str | None):
        return None, (
            "Uploaded custom reference image."
            if ref_image is not None
            else "No gallery reference ID active (uploaded images are searched as-is)."
        )

    def _select_outputs(session: SearchSession):
        """Lightweight selection update — does NOT reload any gallery."""
        sel_img, sel_info = _selected_panel_outputs(session, gallery)
        return session, sel_img, sel_info

    def on_select_main(evt: gr.SelectData, session: SearchSession | None):
        session = _ensure_session(session)
        idx = int(evt.index)
        if 0 <= idx < len(session.main_results):
            session.selected_image_id = session.main_results[idx].image_id
        return _select_outputs(session)

    def on_select_explore(evt: gr.SelectData, session: SearchSession | None):
        session = _ensure_session(session)
        idx = int(evt.index)
        if 0 <= idx < len(session.explore_results):
            session.selected_image_id = session.explore_results[idx].image_id
        return _select_outputs(session)

    def on_select_bookmark(evt: gr.SelectData, session: SearchSession | None):
        session = _ensure_session(session)
        idx = int(evt.index)
        if 0 <= idx < len(session.bookmarks):
            session.selected_image_id = session.bookmarks[idx]
        return _select_outputs(session)

    def on_judge(label: str, session: SearchSession | None):
        """Update judgment state without reloading main/exploration galleries."""
        session = _ensure_session(session)
        if not session.selected_image_id:
            session.status_message = "Select an image first before marking relevance."
            gr.Warning("Click an image in the gallery first.")
        elif session.q0 is None:
            session.status_message = "Run a search first before judging results."
            gr.Warning("Run a search first before judging results.")
        elif label == "undo":
            msg = session.undo_judgment(session.selected_image_id)
            gr.Info(msg)
        else:
            msg = session.set_judgment(session.selected_image_id, label)  # type: ignore[arg-type]
            gr.Info(msg)

        _, sel_info = _selected_panel_outputs(session, gallery)
        return (
            session,
            _status_markdown(session, gallery, model_id),
            sel_info,
            _feedback_queue_markdown(session),
            _refine_button_update(session),
        )

    def on_toggle_bookmark(session: SearchSession | None):
        """Toggle bookmark without reloading main/exploration galleries."""
        session = _ensure_session(session)
        if not session.selected_image_id:
            session.status_message = "Select an image first to bookmark or unbookmark it."
            gr.Warning("Click an image first to bookmark it.")
        else:
            _, msg = session.toggle_bookmark(session.selected_image_id)
            gr.Info(msg)

        _, sel_info = _selected_panel_outputs(session, gallery)
        return (
            session,
            _status_markdown(session, gallery, model_id),
            _bookmark_gallery_items(gallery, session),
            sel_info,
        )

    def on_use_as_reference(session: SearchSession | None, ref_id: str | None):
        session = _ensure_session(session)
        img_id = session.selected_image_id
        if not img_id or not gallery.has_image(img_id):
            session.status_message = "Select an image first to use it as a reference query."
            gr.Warning("Click an image first to use it as a reference.")
            return (
                session,
                ref_id,
                _status_markdown(session, gallery, model_id),
                gr.update(),
                gr.update(),
            )

        img_path = gallery.get_image_path(img_id)
        with Image.open(img_path) as im:
            pil_img = im.convert("RGB")
        session.status_message = (
            f"Loaded {img_id} as Reference Image. Adjust text/lambda and click Search."
        )
        gr.Info(f"Loaded {img_id} as Reference Image.")
        return (
            session,
            img_id,
            _status_markdown(session, gallery, model_id),
            f"Reference gallery ID: `{img_id}` (excluded in composed search)",
            pil_img,
        )

    def on_refine(session: SearchSession | None, ref_id: str | None):
        session = _ensure_session(session)
        had_pending = session.has_pending_judgments()
        msg = session.refine(gallery)
        if had_pending:
            gr.Info(f"Refined to Round {session.round_num}.")
        else:
            gr.Warning(msg)
        return render_full(session, ref_id)

    def on_reset(session: SearchSession | None, ref_id: str | None):
        session = _ensure_session(session)
        session.reset_feedback(gallery)
        gr.Info("Reset to original query (bookmarks preserved).")
        return render_full(session, ref_id)

    def on_clear_ref():
        return None, None, "No gallery reference ID active (uploaded images are searched as-is)."

    initial_session = SearchSession()

    with gr.Blocks(title="CS419 — Interactive Multimodal Image Search") as demo:
        session_state = gr.State(value=None)
        ref_id_state = gr.State(value=None)

        gr.Markdown(
            "# CS419 — Interactive Multimodal Image Search\n"
            "Training-free CLIP (`ViT-L/14`) + exact FAISS cosine retrieval with composed "
            "image–text queries, cumulative Rocchio relevance feedback, MMR exploration, and "
            "a persistent per-session Saved Collection."
        )

        with gr.Row():
            with gr.Column(scale=3):
                text_input = gr.Textbox(
                    label="Text Query",
                    placeholder="e.g., a dog playing on the beach, sunset over mountains, red bus in rain...",
                    lines=1,
                )
                lambda_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=RETRIEVAL_CONFIG.default_lambda,
                    step=0.05,
                    label="Modality Balance (λ: 0 = Image only, 1 = Text only)",
                    info=(
                        "Ignored when only one modality is supplied. Composed queries blend "
                        "visual similarity with textual guidance."
                    ),
                )
                with gr.Row():
                    search_btn = gr.Button("Search", variant="primary")
                    reset_btn = gr.Button("Reset Feedback")

            with gr.Column(scale=2):
                ref_image_input = gr.Image(
                    label="Reference Image (optional)",
                    type="pil",
                    height=180,
                )
                with gr.Row():
                    ref_badge_md = gr.Markdown(
                        "No gallery reference ID active (uploaded images are searched as-is)."
                    )
                    clear_ref_btn = gr.Button("Clear Ref", size="sm")

        status_md = gr.Markdown(
            _status_markdown(initial_session, gallery, model_id)
        )

        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown("### Main Results (Top 10 · Cosine Similarity)")
                main_gallery = gr.Gallery(
                    label="Main Results",
                    columns=5,
                    rows=2,
                    height="auto",
                    object_fit="cover",
                    allow_preview=False,
                )

                with gr.Accordion("Explore Diverse Candidates (MMR · Ranks 11–60)", open=True):
                    explore_gallery = gr.Gallery(
                        label="Exploration Panel (MMR)",
                        columns=6,
                        rows=1,
                        height="auto",
                        object_fit="cover",
                        allow_preview=False,
                    )

                with gr.Accordion("Saved Collection (Bookmarks)", open=False):
                    bookmarks_gallery = gr.Gallery(
                        label="Saved Collection",
                        columns=6,
                        rows=2,
                        height="auto",
                        object_fit="cover",
                        allow_preview=False,
                    )

            with gr.Column(scale=1):
                gr.Markdown("### Selected Image & Feedback")
                selected_preview = gr.Image(
                    label="Selected Image",
                    interactive=False,
                    height=220,
                )
                selected_info_md = gr.Markdown(
                    "_Click any image in Main Results, Exploration Panel, or Saved Collection to inspect and judge it._"
                )
                with gr.Row():
                    rel_btn = gr.Button("✅ Relevant (+)", variant="primary", size="sm")
                    nonrel_btn = gr.Button("❌ Non-Relevant (-)", variant="stop", size="sm")
                with gr.Row():
                    undo_btn = gr.Button("↩️ Undo", size="sm")
                    bookmark_btn = gr.Button("⭐ Bookmark", size="sm")
                use_ref_btn = gr.Button("🔍 Use as Reference Image", size="sm")

                gr.Markdown("---")
                feedback_queue_md = gr.Markdown(_feedback_queue_markdown(initial_session))
                refine_btn = gr.Button("Refine Search (Rocchio)", variant="secondary")

        full_outputs = [
            session_state,
            ref_id_state,
            status_md,
            main_gallery,
            explore_gallery,
            bookmarks_gallery,
            selected_preview,
            selected_info_md,
            feedback_queue_md,
            refine_btn,
            ref_badge_md,
        ]

        select_outputs = [
            session_state,
            selected_preview,
            selected_info_md,
        ]

        judge_outputs = [
            session_state,
            status_md,
            selected_info_md,
            feedback_queue_md,
            refine_btn,
        ]

        bookmark_outputs = [
            session_state,
            status_md,
            bookmarks_gallery,
            selected_info_md,
        ]

        search_btn.click(
            fn=on_search,
            inputs=[text_input, ref_image_input, lambda_slider, session_state, ref_id_state],
            outputs=full_outputs,
        )
        text_input.submit(
            fn=on_search,
            inputs=[text_input, ref_image_input, lambda_slider, session_state, ref_id_state],
            outputs=full_outputs,
        )

        ref_image_input.upload(
            fn=on_ref_image_upload,
            inputs=[ref_image_input, ref_id_state],
            outputs=[ref_id_state, ref_badge_md],
        )
        ref_image_input.clear(
            fn=on_clear_ref,
            inputs=[],
            outputs=[ref_image_input, ref_id_state, ref_badge_md],
        )
        clear_ref_btn.click(
            fn=on_clear_ref,
            inputs=[],
            outputs=[ref_image_input, ref_id_state, ref_badge_md],
        )

        main_gallery.select(
            fn=on_select_main,
            inputs=[session_state],
            outputs=select_outputs,
        )
        explore_gallery.select(
            fn=on_select_explore,
            inputs=[session_state],
            outputs=select_outputs,
        )
        bookmarks_gallery.select(
            fn=on_select_bookmark,
            inputs=[session_state],
            outputs=select_outputs,
        )

        rel_btn.click(
            fn=lambda s: on_judge("relevant", s),
            inputs=[session_state],
            outputs=judge_outputs,
        )
        nonrel_btn.click(
            fn=lambda s: on_judge("non_relevant", s),
            inputs=[session_state],
            outputs=judge_outputs,
        )
        undo_btn.click(
            fn=lambda s: on_judge("undo", s),
            inputs=[session_state],
            outputs=judge_outputs,
        )
        bookmark_btn.click(
            fn=on_toggle_bookmark,
            inputs=[session_state],
            outputs=bookmark_outputs,
        )
        use_ref_btn.click(
            fn=on_use_as_reference,
            inputs=[session_state, ref_id_state],
            outputs=[session_state, ref_id_state, status_md, ref_badge_md, ref_image_input],
        )

        refine_btn.click(
            fn=on_refine,
            inputs=[session_state, ref_id_state],
            outputs=full_outputs,
        )
        reset_btn.click(
            fn=on_reset,
            inputs=[session_state, ref_id_state],
            outputs=full_outputs,
        )

    return demo


def create_service(
    asset_root: Path | None = None,
    model_id: str = MODEL_CONFIG.model_id,
    max_images: int | None = None,
) -> tuple[SearchEngineService, Path]:
    root = asset_root if asset_root is not None else get_asset_root()
    data_dir = get_data_dir(root)
    cache_dir = get_cache_dir(root)

    ensure_coco_val2017(data_dir, expected_count=COCO_VAL2017_EXPECTED_COUNT)
    encoder = CLIPEncoder(model_id=model_id)
    gallery, status = GalleryIndex.load_or_build(
        cache_dir=cache_dir,
        data_dir=data_dir,
        encoder=encoder,
        max_images=max_images,
        batch_size=MODEL_CONFIG.batch_size,
    )
    print(f"[app] Service ready ({status}): {len(gallery)} images from {root}", flush=True)
    return SearchEngineService(encoder=encoder, gallery=gallery), root


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch CS419 Interactive Multimodal Image Search.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share URL.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host.")
    parser.add_argument("--port", type=int, default=7860, help="Server port.")
    parser.add_argument("--model-id", type=str, default=MODEL_CONFIG.model_id)
    parser.add_argument("--subset", type=int, default=None)
    args = parser.parse_args()

    service, root = create_service(model_id=args.model_id, max_images=args.subset)
    demo = build_demo(service)

    allowed_paths = [str(root), str(get_data_dir(root))]
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        allowed_paths=allowed_paths,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
