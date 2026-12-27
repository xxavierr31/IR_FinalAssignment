"""Sleek Gradio interactive UI for CS419 Multimodal Image Search.

Features:
- P0: Text, Image, and Composed Image + Text search modes with adjustable lambda;
      cumulative Rocchio relevance feedback (Relevant / Non-Relevant / Undo);
      Reset to original query.
- P1: MMR Exploration view (up to 6 diverse candidates from ranks 11-60);
      dedicated Saved Collection tab (bookmarks independent of judgments,
      preserved across resets); one-click reuse of any result as a reference image.
- Per-user session isolation via gr.State(value=None).
"""

from __future__ import annotations

import argparse
import html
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

MODE_TEXT = "Text"
MODE_IMAGE = "Image"
MODE_COMPOSED = "Image + Text"

APP_THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

APP_CSS = """
@keyframes csFadeIn {
  from { opacity: 0; transform: translateY(5px); }
  to   { opacity: 1; transform: translateY(0); }
}

@keyframes csPop {
  0%   { transform: scale(0.96); opacity: 0.7; }
  100% { transform: scale(1); opacity: 1; }
}

.gradio-container {
  max-width: 1360px !important;
  margin: 0 auto !important;
  padding-top: 16px !important;
}

/* Header bar */
.cs-hero {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 16px 20px;
  border-radius: 16px;
  background: linear-gradient(135deg, rgba(99,102,241,0.10), rgba(14,165,233,0.06));
  border: 1px solid rgba(99,102,241,0.18);
  margin-bottom: 12px;
}
.cs-hero-title {
  font-size: 1.32rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  margin: 0;
  line-height: 1.2;
}
.cs-hero-sub {
  font-size: 0.84rem;
  opacity: 0.75;
  margin-top: 3px;
}

/* Status pills */
.cs-pills {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 7px;
  animation: csPop 0.18s ease-out;
}
.cs-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  border: 1px solid rgba(148,163,184,0.3);
  background: rgba(148,163,184,0.10);
  white-space: nowrap;
}
.cs-pill-indigo {
  border-color: rgba(99,102,241,0.35);
  background: rgba(99,102,241,0.14);
  color: #4f46e5;
}
.cs-pill-pos {
  border-color: rgba(16,185,129,0.40);
  background: rgba(16,185,129,0.14);
  color: #059669;
}
.cs-pill-neg {
  border-color: rgba(244,63,94,0.40);
  background: rgba(244,63,94,0.14);
  color: #e11d48;
}
.cs-pill-amber {
  border-color: rgba(245,158,11,0.42);
  background: rgba(245,158,11,0.15);
  color: #d97706;
}
.dark .cs-pill-indigo { color: #a5b4fc; }
.dark .cs-pill-pos    { color: #6ee7b7; }
.dark .cs-pill-neg    { color: #fda4af; }
.dark .cs-pill-amber  { color: #fcd34d; }

/* Search card */
.cs-search-card {
  padding: 14px 16px !important;
  border-radius: 16px !important;
  border: 1px solid var(--border-color-primary) !important;
  background: var(--background-fill-primary) !important;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
  margin-bottom: 10px !important;
}

/* Mode switcher radio as sleek segmented control */
.cs-mode-radio .wrap {
  gap: 8px !important;
}
.cs-mode-radio label {
  border-radius: 999px !important;
  padding: 6px 14px !important;
  font-weight: 600 !important;
  font-size: 0.85rem !important;
  transition: all 0.18s ease !important;
}

/* Status banner */
.cs-banner {
  padding: 10px 14px;
  border-radius: 12px;
  border: 1px solid var(--border-color-primary);
  background: var(--background-fill-secondary);
  font-size: 0.86rem;
  animation: csFadeIn 0.2s ease-out;
}
.cs-banner-pending {
  border-color: rgba(99,102,241,0.45);
  background: rgba(99,102,241,0.08);
}

/* Inspector & Feedback cards */
.cs-card {
  padding: 14px !important;
  border-radius: 16px !important;
  border: 1px solid var(--border-color-primary) !important;
  background: var(--background-fill-primary) !important;
  box-shadow: 0 2px 12px rgba(15, 23, 42, 0.04) !important;
}
.cs-meta-box {
  padding: 10px 12px;
  border-radius: 12px;
  background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary);
  font-size: 0.84rem;
  line-height: 1.55;
  animation: csFadeIn 0.18s ease-out;
}
.cs-meta-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 4px;
}
.cs-meta-key {
  opacity: 0.68;
  font-size: 0.78rem;
  font-weight: 500;
}
.cs-meta-val {
  font-weight: 600;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.80rem;
}

/* Feedback queue chips */
.cs-queue-box {
  padding: 10px 12px;
  border-radius: 12px;
  background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary);
  font-size: 0.82rem;
  animation: csFadeIn 0.18s ease-out;
}
.cs-queue-title {
  font-weight: 700;
  font-size: 0.82rem;
  margin-bottom: 6px;
}
.cs-chip-list {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  margin: 4px 0 8px 0;
}
.cs-chip {
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 0.74rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-weight: 600;
  animation: csPop 0.16s ease-out;
}
.cs-chip-pos {
  background: rgba(16,185,129,0.16);
  color: #059669;
  border: 1px solid rgba(16,185,129,0.35);
}
.cs-chip-neg {
  background: rgba(244,63,94,0.15);
  color: #e11d48;
  border: 1px solid rgba(244,63,94,0.35);
}
.dark .cs-chip-pos { color: #6ee7b7; }
.dark .cs-chip-neg { color: #fda4af; }

/* Smooth gallery thumbnail hover animations */
.cs-gallery .thumbnail-item {
  border-radius: 12px !important;
  overflow: hidden !important;
  transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1),
              box-shadow 0.22s ease,
              border-color 0.22s ease !important;
}
.cs-gallery .thumbnail-item:hover {
  transform: translateY(-2px) scale(1.015) !important;
  box-shadow: 0 8px 20px rgba(15, 23, 42, 0.14) !important;
  z-index: 2;
}

/* Smooth button micro-interactions */
button.primary, button.secondary, button.stop {
  transition: transform 0.15s ease, box-shadow 0.15s ease, opacity 0.15s ease !important;
}
button.primary:hover, button.secondary:hover, button.stop:hover {
  transform: translateY(-1px) !important;
}
button.primary:active, button.secondary:active, button.stop:active {
  transform: scale(0.98) !important;
}

/* Empty state card */
.cs-empty {
  text-align: center;
  padding: 24px 16px;
  border-radius: 14px;
  border: 1px dashed var(--border-color-primary);
  opacity: 0.78;
  font-size: 0.88rem;
}

/* Smooth tab fade */
.tabitem {
  animation: csFadeIn 0.2s ease-out;
}
"""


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


def _gallery_items(
    results: list[SearchResult],
    gallery: GalleryIndex,
    prefix: str,
) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for idx, res in enumerate(results, 1):
        img_path = gallery.get_image_path(res.image_id)
        items.append((str(img_path), f"{prefix}{idx} · {res.score:.3f}"))
    return items


def _bookmark_gallery_items(
    gallery: GalleryIndex,
    session: SearchSession,
) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for idx, img_id in enumerate(session.bookmarks, 1):
        if gallery.has_image(img_id):
            img_path = gallery.get_image_path(img_id)
            items.append((str(img_path), f"#{idx} · {img_id}"))
    return items


def _hero_html(session: SearchSession, gallery: GalleryIndex, model_id: str) -> str:
    pos_cnt, neg_cnt = session.judgment_counts()
    mode_label = session.query_mode or "ready"
    return f"""
    <div class="cs-hero">
      <div>
        <div class="cs-hero-title">CLIP Visual Search</div>
        <div class="cs-hero-sub">{len(gallery):,} COCO images · {html.escape(model_id)} · FAISS Cosine + Rocchio + MMR</div>
      </div>
      <div class="cs-pills">
        <span class="cs-pill cs-pill-indigo">Mode: {html.escape(mode_label)}</span>
        <span class="cs-pill">Round {session.round_num}</span>
        <span class="cs-pill cs-pill-pos">+{pos_cnt} Relevant</span>
        <span class="cs-pill cs-pill-neg">-{neg_cnt} Non-Rel</span>
        <span class="cs-pill cs-pill-amber">★ {len(session.bookmarks)} Saved</span>
      </div>
    </div>
    """


def _status_banner_html(session: SearchSession) -> str:
    cls = "cs-banner cs-banner-pending" if session.has_pending_judgments() else "cs-banner"
    msg = html.escape(session.status_message)
    return f'<div class="{cls}">{msg}</div>'


def _selected_card_html(
    session: SearchSession,
    gallery: GalleryIndex,
) -> tuple[str | None, str]:
    img_id = session.selected_image_id
    if not img_id or not gallery.has_image(img_id):
        return (
            None,
            '<div class="cs-empty">Click any photo in <b>Top 10</b> or <b>Explore</b> to inspect, judge, bookmark, or reuse it as a query.</div>',
        )

    img_path = str(gallery.get_image_path(img_id))
    j = session.judgments.get(img_id)
    if j == "relevant":
        j_pill = '<span class="cs-pill cs-pill-pos">✓ Relevant (+)</span>'
    elif j == "non_relevant":
        j_pill = '<span class="cs-pill cs-pill-neg">✕ Non-Relevant (-)</span>'
    else:
        j_pill = '<span class="cs-pill">Unjudged</span>'

    bm_pill = (
        '<span class="cs-pill cs-pill-amber">★ Saved</span>'
        if session.is_bookmarked(img_id)
        else '<span class="cs-pill">Not saved</span>'
    )

    source_txt = "Saved Collection"
    score_txt = "—"
    for rank, r in enumerate(session.main_results, 1):
        if r.image_id == img_id:
            source_txt = f"Top 10 · Rank #{rank}"
            score_txt = f"{r.score:.4f}"
            break
    else:
        for rank, r in enumerate(session.explore_results, 1):
            if r.image_id == img_id:
                source_txt = f"Explore MMR · #{rank}"
                score_txt = f"{r.score:.4f}"
                break

    card = f"""
    <div class="cs-meta-box">
      <div class="cs-meta-row"><span class="cs-meta-key">Image ID</span><span class="cs-meta-val">{html.escape(img_id)}</span></div>
      <div class="cs-meta-row"><span class="cs-meta-key">Source</span><span class="cs-meta-val">{html.escape(source_txt)}</span></div>
      <div class="cs-meta-row"><span class="cs-meta-key">Cosine Sim</span><span class="cs-meta-val">{html.escape(score_txt)}</span></div>
      <div class="cs-pills" style="margin-top:8px;">{j_pill}{bm_pill}</div>
    </div>
    """
    return img_path, card


def _feedback_queue_html(session: SearchSession) -> str:
    pos_ids = [img_id for img_id, lbl in session.judgments.items() if lbl == "relevant"]
    neg_ids = [img_id for img_id, lbl in session.judgments.items() if lbl == "non_relevant"]

    if not pos_ids and not neg_ids:
        return (
            '<div class="cs-queue-box">'
            f'<div class="cs-queue-title">Feedback Queue · Round {session.round_num}</div>'
            '<div style="opacity:0.72;">No judgments yet. Mark photos Relevant or Non-Relevant, then click <b>Refine Results</b>.</div>'
            "</div>"
        )

    pos_chips = "".join(f'<span class="cs-chip cs-chip-pos">+{html.escape(i[-6:])}</span>' for i in pos_ids)
    neg_chips = "".join(f'<span class="cs-chip cs-chip-neg">-{html.escape(i[-6:])}</span>' for i in neg_ids)

    pos_block = (
        f'<div class="cs-meta-key">Relevant ({len(pos_ids)})</div><div class="cs-chip-list">{pos_chips}</div>'
        if pos_ids
        else ""
    )
    neg_block = (
        f'<div class="cs-meta-key">Non-Relevant ({len(neg_ids)})</div><div class="cs-chip-list">{neg_chips}</div>'
        if neg_ids
        else ""
    )
    state_line = (
        '<div style="color:#4f46e5;font-weight:600;margin-top:4px;">Ready to refine — click Refine Results</div>'
        if session.has_pending_judgments()
        else '<div style="opacity:0.72;margin-top:4px;">Applied in current round</div>'
    )
    return (
        '<div class="cs-queue-box">'
        f'<div class="cs-queue-title">Feedback Queue · Round {session.round_num}</div>'
        f"{pos_block}{neg_block}{state_line}"
        "</div>"
    )


def _refine_btn_update(session: SearchSession):
    pos_cnt, neg_cnt = session.judgment_counts()
    if session.has_pending_judgments():
        return gr.update(value=f"✨ Refine Results (+{pos_cnt} / -{neg_cnt})", variant="primary")
    return gr.update(value="✨ Refine Results", variant="secondary")


def _saved_empty_html(session: SearchSession) -> str:
    if session.bookmarks:
        return f'<div class="cs-banner">You have <b>{len(session.bookmarks)}</b> saved image(s). Click any photo to reuse it as a reference query or remove it.</div>'
    return '<div class="cs-empty">No saved images yet. Click <b>⭐ Save</b> on any photo in <b>Search &amp; Explore</b> to collect favorites across searches and resets.</div>'


def _ref_badge_html(ref_id: str | None) -> str:
    if ref_id:
        return f'<span class="cs-pill cs-pill-indigo">Gallery Ref: {html.escape(ref_id)} (excluded in composed results)</span>'
    return '<span class="cs-pill">Upload any photo or reuse a search result</span>'


def build_demo(service: SearchEngineService) -> gr.Blocks:
    gallery = service.gallery
    model_id = service.encoder.model_id

    def render_full(session: SearchSession, ref_id: str | None):
        sel_img, sel_html = _selected_card_html(session, gallery)
        return (
            session,
            ref_id,
            _hero_html(session, gallery, model_id),
            _status_banner_html(session),
            _gallery_items(session.main_results, gallery, prefix="#"),
            _gallery_items(session.explore_results, gallery, prefix="E"),
            _bookmark_gallery_items(gallery, session),
            _saved_empty_html(session),
            sel_img,
            sel_html,
            _feedback_queue_html(session),
            _refine_btn_update(session),
            _ref_badge_html(ref_id),
        )

    def on_mode_change(mode: str):
        show_text = mode in (MODE_TEXT, MODE_COMPOSED)
        show_img = mode in (MODE_IMAGE, MODE_COMPOSED)
        show_lam = mode == MODE_COMPOSED
        return (
            gr.update(visible=show_text),
            gr.update(visible=show_img),
            gr.update(visible=show_lam),
        )

    def on_search(
        mode: str,
        text_query: str,
        ref_image: Image.Image | None,
        lam: float,
        session: SearchSession | None,
        ref_id: str | None,
    ):
        session = _ensure_session(session)
        text_clean = (text_query or "").strip()

        use_text = mode in (MODE_TEXT, MODE_COMPOSED)
        use_img = mode in (MODE_IMAGE, MODE_COMPOSED)

        if use_text and not use_img and not text_clean:
            session.status_message = "Please enter a text query to search."
            gr.Warning("Enter a text query first.")
            return render_full(session, ref_id)
        if use_img and not use_text and ref_image is None:
            session.status_message = "Please upload or select a reference image to search."
            gr.Warning("Upload a reference image first.")
            return render_full(session, ref_id)
        if use_text and use_img and not text_clean and ref_image is None:
            session.status_message = "Provide a reference image, text query, or both."
            gr.Warning("Provide a reference image and/or text query.")
            return render_full(session, ref_id)

        try:
            text_vec = service.encode_text(text_clean) if (use_text and text_clean) else None
            image_vec = None
            active_ref_id = None
            if use_img and ref_image is not None:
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
                query_text=text_clean if use_text else "",
                query_image_id=active_ref_id,
            )
        except Exception as exc:
            session.status_message = f"Search error: {exc}"
            gr.Warning(f"Search error: {exc}")

        return render_full(session, ref_id)

    def on_ref_upload(ref_image: Image.Image | None):
        if ref_image is None:
            return None, _ref_badge_html(None)
        return None, '<span class="cs-pill cs-pill-indigo">Custom uploaded image</span>'

    def on_clear_ref():
        return None, None, _ref_badge_html(None)

    def _select_update(session: SearchSession):
        sel_img, sel_html = _selected_card_html(session, gallery)
        return session, sel_img, sel_html

    def on_select_main(evt: gr.SelectData, session: SearchSession | None):
        session = _ensure_session(session)
        idx = int(evt.index)
        if 0 <= idx < len(session.main_results):
            session.selected_image_id = session.main_results[idx].image_id
        return _select_update(session)

    def on_select_explore(evt: gr.SelectData, session: SearchSession | None):
        session = _ensure_session(session)
        idx = int(evt.index)
        if 0 <= idx < len(session.explore_results):
            session.selected_image_id = session.explore_results[idx].image_id
        return _select_update(session)

    def on_select_saved(evt: gr.SelectData, session: SearchSession | None):
        session = _ensure_session(session)
        idx = int(evt.index)
        if 0 <= idx < len(session.bookmarks):
            img_id = session.bookmarks[idx]
            session.selected_image_id = img_id
            img_path = str(gallery.get_image_path(img_id)) if gallery.has_image(img_id) else None
            info = (
                f'<div class="cs-meta-box">'
                f'<div class="cs-meta-row"><span class="cs-meta-key">Saved Image</span><span class="cs-meta-val">{html.escape(img_id)}</span></div>'
                f'<div class="cs-pills" style="margin-top:6px;"><span class="cs-pill cs-pill-amber">★ In Collection</span></div>'
                f"</div>"
            )
            return session, img_path, info
        return session, None, '<div class="cs-empty">Click a saved photo to reuse or remove it.</div>'

    def on_judge(label: str, session: SearchSession | None):
        session = _ensure_session(session)
        if not session.selected_image_id:
            session.status_message = "Click a photo first before marking relevance."
            gr.Warning("Click a photo first.")
        elif session.q0 is None:
            session.status_message = "Run a search first before judging results."
            gr.Warning("Run a search first.")
        elif label == "undo":
            msg = session.undo_judgment(session.selected_image_id)
            gr.Info(msg)
        else:
            msg = session.set_judgment(session.selected_image_id, label)  # type: ignore[arg-type]
            gr.Info(msg)

        _, sel_html = _selected_card_html(session, gallery)
        return (
            session,
            _hero_html(session, gallery, model_id),
            _status_banner_html(session),
            sel_html,
            _feedback_queue_html(session),
            _refine_btn_update(session),
        )

    def on_toggle_bookmark(session: SearchSession | None):
        session = _ensure_session(session)
        if not session.selected_image_id:
            session.status_message = "Click a photo first to save or unsave it."
            gr.Warning("Click a photo first.")
        else:
            _, msg = session.toggle_bookmark(session.selected_image_id)
            gr.Info(msg)

        _, sel_html = _selected_card_html(session, gallery)
        return (
            session,
            _hero_html(session, gallery, model_id),
            _status_banner_html(session),
            _bookmark_gallery_items(gallery, session),
            _saved_empty_html(session),
            sel_html,
        )

    def on_remove_saved(session: SearchSession | None):
        session = _ensure_session(session)
        img_id = session.selected_image_id
        if img_id and session.is_bookmarked(img_id):
            _, msg = session.toggle_bookmark(img_id)
            gr.Info(msg)
        else:
            gr.Warning("Select a saved photo first.")
        return (
            session,
            _hero_html(session, gallery, model_id),
            _bookmark_gallery_items(gallery, session),
            _saved_empty_html(session),
            None,
            '<div class="cs-empty">Click a saved photo to reuse or remove it.</div>',
        )

    def on_use_as_reference(session: SearchSession | None, ref_id: str | None):
        session = _ensure_session(session)
        img_id = session.selected_image_id
        if not img_id or not gallery.has_image(img_id):
            gr.Warning("Click a photo first to use it as a reference.")
            return (
                session,
                ref_id,
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
            )

        img_path = gallery.get_image_path(img_id)
        with Image.open(img_path) as im:
            pil_img = im.convert("RGB")

        session.status_message = (
            f"Loaded {img_id} as reference in Image + Text mode. Add optional text guidance or adjust λ, then click Search."
        )
        gr.Info(f"Loaded {img_id} as Reference Image.")
        return (
            session,
            img_id,
            _status_banner_html(session),
            gr.update(value=MODE_COMPOSED),  # switch mode to Image + Text
            gr.update(visible=True),         # show text input
            gr.update(visible=True),         # show ref image column
            gr.update(visible=True),         # show lambda slider
            pil_img,                         # load PIL image
            _ref_badge_html(img_id),         # update badge
            gr.update(selected="tab_search"),  # jump to Search & Explore tab
        )

    def on_refine(session: SearchSession | None, ref_id: str | None):
        session = _ensure_session(session)
        had_pending = session.has_pending_judgments()
        msg = session.refine(gallery)
        if had_pending:
            gr.Info(f"Refined results · Round {session.round_num}")
        else:
            gr.Warning(msg)
        return render_full(session, ref_id)

    def on_reset(session: SearchSession | None, ref_id: str | None):
        session = _ensure_session(session)
        session.reset_feedback(gallery)
        gr.Info("Reset to original query (saved collection preserved).")
        return render_full(session, ref_id)

    initial_session = SearchSession()

    with gr.Blocks(title="CLIP Visual Search — CS419") as demo:
        session_state = gr.State(value=None)
        ref_id_state = gr.State(value=None)

        hero_html = gr.HTML(_hero_html(initial_session, gallery, model_id))

        with gr.Tabs(selected="tab_search") as top_tabs:
            # ── TAB 1: SEARCH & EXPLORE ──────────────────────────────────────
            with gr.Tab("🔍 Search & Explore", id="tab_search"):
                with gr.Group(elem_classes=["cs-search-card"]):
                    with gr.Row(equal_height=True):
                        mode_radio = gr.Radio(
                            choices=[MODE_TEXT, MODE_IMAGE, MODE_COMPOSED],
                            value=MODE_TEXT,
                            label="Search Mode",
                            show_label=False,
                            container=False,
                            elem_classes=["cs-mode-radio"],
                            scale=3,
                        )
                        search_btn = gr.Button("Search", variant="primary", scale=1)

                    with gr.Row():
                        with gr.Column(scale=3):
                            text_input = gr.Textbox(
                                label="Text Query",
                                show_label=False,
                                placeholder="Describe what you're looking for (e.g., a dog playing on the beach, red bus in rain, skateboarder at sunset)...",
                                lines=1,
                                visible=True,
                            )
                            lambda_slider = gr.Slider(
                                minimum=0.0,
                                maximum=1.0,
                                value=RETRIEVAL_CONFIG.default_lambda,
                                step=0.05,
                                label="Modality Balance λ (0 = Image only · 1 = Text only)",
                                info="Blends visual similarity with textual guidance.",
                                visible=False,
                            )

                        with gr.Column(scale=2, visible=False) as ref_image_col:
                            ref_image_input = gr.Image(
                                label="Reference Image",
                                type="pil",
                                height=160,
                            )
                            with gr.Row():
                                ref_badge_html = gr.HTML(_ref_badge_html(None))
                                clear_ref_btn = gr.Button("Clear", size="sm", scale=0)

                status_banner_html = gr.HTML(_status_banner_html(initial_session))

                with gr.Row():
                    # Left workspace: Clean tabbed results (Top 10 vs MMR Explore)
                    with gr.Column(scale=3):
                        with gr.Tabs():
                            with gr.Tab("Top 10 Results"):
                                main_gallery = gr.Gallery(
                                    label="Main Results",
                                    show_label=False,
                                    columns=5,
                                    rows=2,
                                    height="auto",
                                    object_fit="cover",
                                    allow_preview=False,
                                    elem_classes=["cs-gallery"],
                                )
                            with gr.Tab("Explore Diverse (MMR · Ranks 11–60)"):
                                gr.HTML(
                                    '<div class="cs-banner" style="margin-bottom:8px;">'
                                    "Diverse exploratory candidates selected via <b>Maximal Marginal Relevance (η = 0.7)</b> "
                                    "from ranks 11–60. Click any photo here to mark it Relevant/Non-Relevant or save it."
                                    "</div>"
                                )
                                explore_gallery = gr.Gallery(
                                    label="Explore Diverse",
                                    show_label=False,
                                    columns=3,
                                    rows=2,
                                    height="auto",
                                    object_fit="cover",
                                    allow_preview=False,
                                    elem_classes=["cs-gallery"],
                                )

                    # Right docked inspector & feedback controls
                    with gr.Column(scale=1, elem_classes=["cs-card"]):
                        selected_preview = gr.Image(
                            label="Selected Photo",
                            show_label=False,
                            interactive=False,
                            height=210,
                        )
                        selected_info_html = gr.HTML(
                            _selected_card_html(initial_session, gallery)[1]
                        )
                        with gr.Row():
                            rel_btn = gr.Button("👍 Relevant", variant="primary", size="sm")
                            nonrel_btn = gr.Button("👎 Non-Rel", variant="stop", size="sm")
                        with gr.Row():
                            undo_btn = gr.Button("↩️ Undo", size="sm")
                            bookmark_btn = gr.Button("⭐ Save", size="sm")
                        use_ref_btn = gr.Button("🔍 Use as Reference", size="sm")

                        feedback_queue_html = gr.HTML(_feedback_queue_html(initial_session))
                        with gr.Row():
                            refine_btn = gr.Button("✨ Refine Results", variant="secondary", scale=2)
                            reset_btn = gr.Button("↺ Reset", size="sm", scale=1)

            # ── TAB 2: SAVED COLLECTION ──────────────────────────────────────
            with gr.Tab("⭐ Saved Collection", id="tab_saved"):
                saved_empty_html = gr.HTML(_saved_empty_html(initial_session))
                with gr.Row():
                    with gr.Column(scale=3):
                        bookmarks_gallery = gr.Gallery(
                            label="Saved Collection",
                            show_label=False,
                            columns=5,
                            rows=2,
                            height="auto",
                            object_fit="cover",
                            allow_preview=False,
                            elem_classes=["cs-gallery"],
                        )
                    with gr.Column(scale=1, elem_classes=["cs-card"]):
                        saved_preview = gr.Image(
                            label="Saved Preview",
                            show_label=False,
                            interactive=False,
                            height=210,
                        )
                        saved_info_html = gr.HTML(
                            '<div class="cs-empty">Click a saved photo to reuse or remove it.</div>'
                        )
                        saved_use_ref_btn = gr.Button("🔍 Use as Reference", variant="primary", size="sm")
                        saved_remove_btn = gr.Button("🗑️ Remove from Saved", variant="stop", size="sm")

        full_outputs = [
            session_state,
            ref_id_state,
            hero_html,
            status_banner_html,
            main_gallery,
            explore_gallery,
            bookmarks_gallery,
            saved_empty_html,
            selected_preview,
            selected_info_html,
            feedback_queue_html,
            refine_btn,
            ref_badge_html,
        ]

        select_outputs = [
            session_state,
            selected_preview,
            selected_info_html,
        ]

        judge_outputs = [
            session_state,
            hero_html,
            status_banner_html,
            selected_info_html,
            feedback_queue_html,
            refine_btn,
        ]

        bookmark_outputs = [
            session_state,
            hero_html,
            status_banner_html,
            bookmarks_gallery,
            saved_empty_html,
            selected_info_html,
        ]

        use_ref_outputs = [
            session_state,
            ref_id_state,
            status_banner_html,
            mode_radio,
            text_input,
            ref_image_col,
            lambda_slider,
            ref_image_input,
            ref_badge_html,
            top_tabs,
        ]

        mode_radio.change(
            fn=on_mode_change,
            inputs=[mode_radio],
            outputs=[text_input, ref_image_col, lambda_slider],
        )

        search_btn.click(
            fn=on_search,
            inputs=[mode_radio, text_input, ref_image_input, lambda_slider, session_state, ref_id_state],
            outputs=full_outputs,
        )
        text_input.submit(
            fn=on_search,
            inputs=[mode_radio, text_input, ref_image_input, lambda_slider, session_state, ref_id_state],
            outputs=full_outputs,
        )

        ref_image_input.upload(
            fn=on_ref_upload,
            inputs=[ref_image_input],
            outputs=[ref_id_state, ref_badge_html],
        )
        ref_image_input.clear(
            fn=on_clear_ref,
            inputs=[],
            outputs=[ref_image_input, ref_id_state, ref_badge_html],
        )
        clear_ref_btn.click(
            fn=on_clear_ref,
            inputs=[],
            outputs=[ref_image_input, ref_id_state, ref_badge_html],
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
            fn=on_select_saved,
            inputs=[session_state],
            outputs=[session_state, saved_preview, saved_info_html],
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
            outputs=use_ref_outputs,
        )
        saved_use_ref_btn.click(
            fn=on_use_as_reference,
            inputs=[session_state, ref_id_state],
            outputs=use_ref_outputs,
        )
        saved_remove_btn.click(
            fn=on_remove_saved,
            inputs=[session_state],
            outputs=[
                session_state,
                hero_html,
                bookmarks_gallery,
                saved_empty_html,
                saved_preview,
                saved_info_html,
            ],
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


def launch_demo(
    service: SearchEngineService,
    asset_root: Path | None = None,
    *,
    host: str = "0.0.0.0",
    port: int = 7860,
    share: bool = False,
) -> None:
    root = asset_root if asset_root is not None else get_asset_root()
    demo = build_demo(service)
    allowed_paths = [str(root), str(get_data_dir(root))]
    demo.launch(
        server_name=host,
        server_port=port,
        share=share,
        allowed_paths=allowed_paths,
        theme=APP_THEME,
        css=APP_CSS,
    )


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
    launch_demo(service, asset_root=root, host=args.host, port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
