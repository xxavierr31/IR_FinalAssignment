"""Clean, Google-style Gradio UI for CS419 Interactive Multimodal Image Search.

Features:
- P0: Text, Image, and Image + Text modes with clean pill mode switcher, single-row
      search bar, and modality balance slider (lambda); Google-like normal browsing
      with opt-in Refine Results mode enabling thumbs-up / thumbs-down voting
      (Relevant / Not Relevant / Remove Judgment) and cumulative Rocchio refinement;
      Reset to original query.
- P1: Slide-in / slide-out "Help improve your engine" MMR side panel (6 diverse
      candidates from ranks 11-60); dedicated Saved Collection tab (independent of
      judgments, preserved across resets); one-click Use as Reference.
- Zero emojis; crisp monochrome/semantic SVG icons; per-user gr.State isolation.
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
    PROJECT_ROOT,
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

ICONS_DIR = Path(__file__).resolve().parent / "icons"

# Inline SVGs for fixed status slots (no emojis, no chip floods)
SVG_THUMBS_UP_ON = (
    '<svg class="cs-ico cs-ico-pos" viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M7 10v12"/><path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"/></svg>'
)
SVG_THUMBS_UP_OFF = (
    '<svg class="cs-ico cs-ico-muted" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M7 10v12"/><path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"/></svg>'
)
SVG_THUMBS_DOWN_ON = (
    '<svg class="cs-ico cs-ico-neg" viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M17 14V2"/><path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"/></svg>'
)
SVG_THUMBS_DOWN_OFF = (
    '<svg class="cs-ico cs-ico-muted" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M17 14V2"/><path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"/></svg>'
)
SVG_BOOKMARK_ON = (
    '<svg class="cs-ico cs-ico-amber" viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/></svg>'
)
SVG_BOOKMARK_OFF = (
    '<svg class="cs-ico cs-ico-muted" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/></svg>'
)

APP_THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

APP_CSS = """
@keyframes csFadeIn {
  from { opacity: 0; transform: translateY(4px); }
  to   { opacity: 1; transform: translateY(0); }
}

@keyframes csSlideInRight {
  from { opacity: 0; transform: translateX(22px); }
  to   { opacity: 1; transform: translateX(0); }
}

.gradio-container {
  max-width: 1380px !important;
  margin: 0 auto !important;
  padding: 18px 20px 40px 20px !important;
}

/* Minimal centered brand header */
.cs-brand {
  text-align: center;
  padding: 8px 0 6px 0;
}
.cs-brand-title {
  font-size: 1.75rem;
  font-weight: 700;
  letter-spacing: -0.03em;
  margin: 0;
}
.cs-brand-sub {
  font-size: 0.85rem;
  opacity: 0.65;
  margin-top: 4px;
}

/* Centered Google-style search stage */
.cs-search-stage {
  max-width: 760px !important;
  margin: 6px auto 18px auto !important;
  padding: 0 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

/* Segmented mode pill bar */
.cs-mode-bar {
  max-width: 390px !important;
  margin: 0 auto 14px auto !important;
  padding: 4px !important;
  border-radius: 999px !important;
  background: var(--background-fill-secondary) !important;
  border: 1px solid var(--border-color-primary) !important;
  gap: 4px !important;
}
.cs-mode-bar button {
  border-radius: 999px !important;
  font-size: 0.85rem !important;
  font-weight: 600 !important;
  min-height: 36px !important;
  padding: 6px 14px !important;
  box-shadow: none !important;
  transition: all 0.18s ease !important;
}

/* Single-row Google-like search bar */
.cs-query-row {
  align-items: stretch !important;
  gap: 8px !important;
}
.cs-query-row textarea,
.cs-query-row input[type="text"] {
  border-radius: 999px !important;
  padding: 11px 18px !important;
  font-size: 0.96rem !important;
}
.cs-query-row .cs-search-btn {
  border-radius: 999px !important;
  min-height: 44px !important;
  font-weight: 600 !important;
}

/* Centered image upload container with zero overlapping elements */
.cs-upload-stage {
  max-width: 520px !important;
  margin: 14px auto 0 auto !important;
  padding: 14px 16px !important;
  border-radius: 16px !important;
  border: 1px solid var(--border-color-primary) !important;
  background: var(--background-fill-primary) !important;
  animation: csFadeIn 0.2s ease-out;
}
.cs-upload-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 0.82rem;
  opacity: 0.78;
  padding: 4px 2px 0 2px;
}
.cs-img-search-wrap {
  max-width: 240px !important;
  margin: 10px auto 0 auto !important;
}

/* Results toolbar */
.cs-toolbar {
  align-items: center !important;
  padding: 10px 14px !important;
  border-radius: 14px !important;
  border: 1px solid var(--border-color-primary) !important;
  background: var(--background-fill-primary) !important;
  margin-bottom: 12px !important;
  gap: 8px !important;
  animation: csFadeIn 0.18s ease-out;
}
.cs-summary-line {
  font-size: 0.90rem;
  font-weight: 500;
}
.cs-summary-muted {
  opacity: 0.68;
  font-size: 0.83rem;
  margin-left: 8px;
}

/* Refine voting toolbar (shown only after clicking Refine Results) */
.cs-refine-bar {
  align-items: center !important;
  padding: 10px 14px !important;
  border-radius: 14px !important;
  border: 1px solid rgba(99, 102, 241, 0.35) !important;
  background: rgba(99, 102, 241, 0.06) !important;
  margin-bottom: 12px !important;
  gap: 8px !important;
  animation: csFadeIn 0.2s ease-out;
}

/* Fixed inline SVG icons */
.cs-icon-strip {
  display: inline-flex;
  align-items: center;
  gap: 14px;
  font-size: 0.86rem;
  font-weight: 600;
}
.cs-icon-slot {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.cs-ico {
  width: 18px;
  height: 18px;
  flex-shrink: 0;
  transition: transform 0.16s ease, color 0.16s ease;
}
.cs-ico-pos   { color: #10b981; }
.cs-ico-neg   { color: #f43f5e; }
.cs-ico-amber { color: #d97706; }
.cs-ico-muted { color: #94a3b8; opacity: 0.45; }

/* Selected image inspector card */
.cs-inspector {
  padding: 14px 16px !important;
  border-radius: 16px !important;
  border: 1px solid var(--border-color-primary) !important;
  background: var(--background-fill-primary) !important;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06) !important;
  margin-bottom: 14px !important;
  animation: csFadeIn 0.18s ease-out;
}
.cs-meta-clean {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 4px 2px 8px 2px;
}
.cs-meta-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.cs-meta-title {
  font-size: 0.96rem;
  font-weight: 700;
  letter-spacing: -0.01em;
}
.cs-meta-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 18px;
  font-size: 0.85rem;
}
.cs-meta-label {
  opacity: 0.65;
  margin-right: 6px;
}
.cs-meta-value {
  font-weight: 600;
}

/* Slide-in side panel ("Help improve your engine") */
.cs-side-panel {
  padding: 14px 16px !important;
  border-radius: 16px !important;
  border: 1px solid var(--border-color-primary) !important;
  background: var(--background-fill-primary) !important;
  box-shadow: -4px 4px 24px rgba(15, 23, 42, 0.07) !important;
  animation: csSlideInRight 0.24s cubic-bezier(0.22, 1, 0.36, 1) !important;
}
.cs-side-title {
  font-size: 1.0rem;
  font-weight: 700;
  margin: 0;
}
.cs-side-sub {
  font-size: 0.82rem;
  opacity: 0.72;
  margin-top: 3px;
  margin-bottom: 10px;
}

/* Smooth thumbnail hover transitions */
.cs-gallery .thumbnail-item {
  border-radius: 12px !important;
  overflow: hidden !important;
  transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1),
              box-shadow 0.2s ease !important;
}
.cs-gallery .thumbnail-item:hover {
  transform: translateY(-2px) scale(1.015) !important;
  box-shadow: 0 8px 18px rgba(15, 23, 42, 0.13) !important;
  z-index: 2;
}

button.primary, button.secondary, button.stop {
  transition: transform 0.14s ease, box-shadow 0.14s ease !important;
}
button.primary:active, button.secondary:active, button.stop:active {
  transform: scale(0.98) !important;
}

/* Calm empty state */
.cs-empty {
  text-align: center;
  padding: 36px 20px;
  border-radius: 16px;
  border: 1px dashed var(--border-color-primary);
  opacity: 0.75;
  font-size: 0.90rem;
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


def _icon(name: str) -> str:
    return str(ICONS_DIR / f"{name}.svg")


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


def _toolbar_summary_html(session: SearchSession) -> str:
    if session.q0 is None:
        return ""
    mode_desc = {
        "text": f'Results for "{html.escape(session.query_text)}"',
        "image": "Visual similarity results",
        "composed": f'Composed results (lambda = {session.lam:.2f})',
    }.get(session.query_mode, "Search results")
    round_str = f"Round {session.round_num}" if session.round_num > 0 else "Initial search"
    return (
        f'<div class="cs-summary-line">{mode_desc}'
        f'<span class="cs-summary-muted">{len(session.main_results)} results · {round_str}</span>'
        f"</div>"
    )


def _refine_status_html(session: SearchSession) -> str:
    pos_cnt, neg_cnt = session.judgment_counts()
    up_svg = SVG_THUMBS_UP_ON if pos_cnt > 0 else SVG_THUMBS_UP_OFF
    dn_svg = SVG_THUMBS_DOWN_ON if neg_cnt > 0 else SVG_THUMBS_DOWN_OFF
    hint = (
        "Click Apply Refinement to update rankings."
        if session.has_pending_judgments()
        else "Select images below and vote Relevant or Not Relevant."
    )
    return (
        '<div class="cs-icon-strip">'
        f'<span class="cs-icon-slot" title="Relevant">{up_svg}<span>{pos_cnt} Relevant</span></span>'
        f'<span class="cs-icon-slot" title="Not Relevant">{dn_svg}<span>{neg_cnt} Not Relevant</span></span>'
        f'<span class="cs-summary-muted" style="font-weight:400;">{html.escape(hint)}</span>'
        "</div>"
    )


def _selected_metadata_html(session: SearchSession, gallery: GalleryIndex) -> str:
    img_id = session.selected_image_id
    if not img_id or not gallery.has_image(img_id):
        return ""

    j = session.judgments.get(img_id)
    up_svg = SVG_THUMBS_UP_ON if j == "relevant" else SVG_THUMBS_UP_OFF
    dn_svg = SVG_THUMBS_DOWN_ON if j == "non_relevant" else SVG_THUMBS_DOWN_OFF
    bm_svg = SVG_BOOKMARK_ON if session.is_bookmarked(img_id) else SVG_BOOKMARK_OFF

    if j == "relevant":
        judge_text = "Relevant"
    elif j == "non_relevant":
        judge_text = "Not Relevant"
    else:
        judge_text = "Not rated"

    source_txt = "Saved Collection"
    sim_txt = "N/A"
    for rank, r in enumerate(session.main_results, 1):
        if r.image_id == img_id:
            source_txt = f"Result #{rank}"
            sim_txt = f"{r.score:.3f}"
            break
    else:
        for rank, r in enumerate(session.explore_results, 1):
            if r.image_id == img_id:
                source_txt = f"Engine suggestion #{rank}"
                sim_txt = f"{r.score:.3f}"
                break

    return f"""
    <div class="cs-meta-clean">
      <div class="cs-meta-header">
        <span class="cs-meta-title">Image {html.escape(img_id)}</span>
        <span class="cs-icon-strip">
          <span class="cs-icon-slot" title="Relevant">{up_svg}</span>
          <span class="cs-icon-slot" title="Not Relevant">{dn_svg}</span>
          <span class="cs-icon-slot" title="Saved">{bm_svg}</span>
        </span>
      </div>
      <div class="cs-meta-grid">
        <div><span class="cs-meta-label">Similarity to your search:</span><span class="cs-meta-value">{html.escape(sim_txt)}</span></div>
        <div><span class="cs-meta-label">Position:</span><span class="cs-meta-value">{html.escape(source_txt)}</span></div>
        <div><span class="cs-meta-label">Rating:</span><span class="cs-meta-value">{html.escape(judge_text)}</span></div>
      </div>
    </div>
    """


def _ref_status_html(ref_id: str | None, has_image: bool) -> str:
    if ref_id:
        return f'<div class="cs-upload-meta"><span>Reference gallery image: <b>{html.escape(ref_id)}</b> (excluded from composed results)</span></div>'
    if has_image:
        return '<div class="cs-upload-meta"><span>Custom reference image ready</span></div>'
    return '<div class="cs-upload-meta"><span>Upload an image or click "Use as Reference" on any search result</span></div>'


def _saved_header_html(session: SearchSession) -> str:
    if not session.bookmarks:
        return '<div class="cs-empty">No saved images yet. Select any search result and click Save to build your collection.</div>'
    return f'<div class="cs-summary-line">Saved Collection <span class="cs-summary-muted">{len(session.bookmarks)} image(s) · preserved across searches and resets</span></div>'


def _apply_btn_update(session: SearchSession):
    if session.has_pending_judgments():
        return gr.update(value="Apply Refinement", variant="primary", interactive=True)
    return gr.update(value="Apply Refinement", variant="secondary", interactive=True)


def build_demo(service: SearchEngineService) -> gr.Blocks:
    gallery = service.gallery

    def _mode_ui_updates(mode: str):
        is_text = mode == MODE_TEXT
        is_img = mode == MODE_IMAGE
        is_comp = mode == MODE_COMPOSED
        return (
            mode,
            gr.update(variant="primary" if is_text else "secondary"),
            gr.update(variant="primary" if is_img else "secondary"),
            gr.update(variant="primary" if is_comp else "secondary"),
            gr.update(visible=is_text or is_comp),    # query_row (textbox + Search button)
            gr.update(visible=is_img or is_comp),     # upload_stage
            gr.update(visible=is_img),                # image_search_btn_wrap
            gr.update(visible=is_comp),               # lambda_slider
        )

    def on_start_loading():
        """Immediately clear and hide stale selected-image metadata before search/refine runs."""
        return (
            gr.update(visible=False),  # inspector_group
            None,                      # selected_preview
            "",                        # selected_info_html
        )

    def _render_search_results(
        session: SearchSession,
        ref_id: str | None,
        refine_mode: bool,
        help_open: bool,
    ):
        has_results = session.q0 is not None
        return (
            session,
            ref_id,
            refine_mode,
            help_open,
            gr.update(visible=has_results),                                # results_toolbar
            _toolbar_summary_html(session),                                # toolbar_summary_html
            gr.update(visible=has_results and refine_mode),                # refine_bar
            _refine_status_html(session),                                  # refine_status_html
            _apply_btn_update(session),                                    # apply_refine_btn
            gr.update(visible=False),                                      # inspector_group (clean on reload)
            None,                                                          # selected_preview
            "",                                                            # selected_info_html
            gr.update(visible=refine_mode),                                # voting_row
            gr.update(visible=not has_results),                            # initial_empty_html
            gr.update(value=_gallery_items(session.main_results, gallery, "#"), visible=has_results),
            gr.update(visible=has_results and help_open),                  # side_panel
            _gallery_items(session.explore_results, gallery, "S"),         # explore_gallery
            _bookmark_gallery_items(gallery, session),                     # bookmarks_gallery
            _saved_header_html(session),                                   # saved_header_html
            gr.update(
                value="Hide Help Panel" if help_open else "Help improve your engine",
                variant="primary" if help_open else "secondary",
            ),
            gr.update(
                value="Refining..." if refine_mode else "Refine Results",
                variant="primary" if refine_mode else "secondary",
            ),
        )

    def on_search(
        mode: str,
        text_query: str,
        ref_image: Image.Image | None,
        lam: float,
        session: SearchSession | None,
        ref_id: str | None,
        refine_mode: bool,
        help_open: bool,
    ):
        session = _ensure_session(session)
        text_clean = (text_query or "").strip()

        use_text = mode in (MODE_TEXT, MODE_COMPOSED)
        use_img = mode in (MODE_IMAGE, MODE_COMPOSED)

        if use_text and not use_img and not text_clean:
            gr.Warning("Enter a text query to search.")
            return _render_search_results(session, ref_id, refine_mode, help_open)
        if use_img and not use_text and ref_image is None:
            gr.Warning("Upload or select a reference image to search.")
            return _render_search_results(session, ref_id, refine_mode, help_open)
        if use_text and use_img and not text_clean and ref_image is None:
            gr.Warning("Provide a text query, a reference image, or both.")
            return _render_search_results(session, ref_id, refine_mode, help_open)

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
            # Start fresh searches in clean Google-like browsing mode
            refine_mode = False
        except Exception as exc:
            gr.Warning(f"Search error: {exc}")

        return _render_search_results(session, ref_id, refine_mode, help_open)

    def on_toggle_refine_mode(
        session: SearchSession | None,
        refine_mode: bool,
    ):
        session = _ensure_session(session)
        if session.q0 is None:
            gr.Warning("Run a search first.")
            return (
                refine_mode,
                gr.update(visible=False),
                _refine_status_html(session),
                _apply_btn_update(session),
                gr.update(visible=False),
                gr.update(value="Refine Results", variant="secondary"),
            )
        new_mode = not refine_mode
        if new_mode:
            gr.Info("Refine mode enabled. Select photos and vote Relevant or Not Relevant.")
        return (
            new_mode,
            gr.update(visible=new_mode),
            _refine_status_html(session),
            _apply_btn_update(session),
            gr.update(visible=new_mode),
            gr.update(
                value="Refining..." if new_mode else "Refine Results",
                variant="primary" if new_mode else "secondary",
            ),
        )

    def on_exit_refine_mode(session: SearchSession | None):
        session = _ensure_session(session)
        return (
            False,
            gr.update(visible=False),
            _refine_status_html(session),
            _apply_btn_update(session),
            gr.update(visible=False),
            gr.update(value="Refine Results", variant="secondary"),
        )

    def on_toggle_help_panel(session: SearchSession | None, help_open: bool):
        session = _ensure_session(session)
        if session.q0 is None:
            gr.Warning("Run a search first.")
            return False, gr.update(visible=False), gr.update(value="Help improve your engine", variant="secondary")
        new_open = not help_open
        return (
            new_open,
            gr.update(visible=new_open),
            gr.update(
                value="Hide Help Panel" if new_open else "Help improve your engine",
                variant="primary" if new_open else "secondary",
            ),
        )

    def on_close_help_panel():
        return (
            False,
            gr.update(visible=False),
            gr.update(value="Help improve your engine", variant="secondary"),
        )

    def _select_photo(session: SearchSession, refine_mode: bool):
        img_id = session.selected_image_id
        if not img_id or not gallery.has_image(img_id):
            return session, gr.update(visible=False), None, "", gr.update(visible=refine_mode)
        img_path = str(gallery.get_image_path(img_id))
        return (
            session,
            gr.update(visible=True),
            img_path,
            _selected_metadata_html(session, gallery),
            gr.update(visible=refine_mode),
        )

    def on_select_main(evt: gr.SelectData, session: SearchSession | None, refine_mode: bool):
        session = _ensure_session(session)
        idx = int(evt.index)
        if 0 <= idx < len(session.main_results):
            session.selected_image_id = session.main_results[idx].image_id
        return _select_photo(session, refine_mode)

    def on_select_explore(evt: gr.SelectData, session: SearchSession | None, refine_mode: bool):
        session = _ensure_session(session)
        idx = int(evt.index)
        if 0 <= idx < len(session.explore_results):
            session.selected_image_id = session.explore_results[idx].image_id
        return _select_photo(session, refine_mode)

    def on_close_inspector(session: SearchSession | None):
        session = _ensure_session(session)
        session.selected_image_id = None
        return session, gr.update(visible=False), None, ""

    def on_judge(label: str, session: SearchSession | None):
        session = _ensure_session(session)
        if not session.selected_image_id:
            gr.Warning("Select an image first.")
        elif session.q0 is None:
            gr.Warning("Run a search first.")
        elif label == "remove":
            msg = session.undo_judgment(session.selected_image_id)
            gr.Info(msg)
        else:
            msg = session.set_judgment(session.selected_image_id, label)  # type: ignore[arg-type]
            gr.Info(msg)

        return (
            session,
            _selected_metadata_html(session, gallery),
            _refine_status_html(session),
            _apply_btn_update(session),
        )

    def on_toggle_bookmark(session: SearchSession | None):
        session = _ensure_session(session)
        if not session.selected_image_id:
            gr.Warning("Select an image first.")
        else:
            _, msg = session.toggle_bookmark(session.selected_image_id)
            gr.Info(msg)
        return (
            session,
            _selected_metadata_html(session, gallery),
            _bookmark_gallery_items(gallery, session),
            _saved_header_html(session),
        )

    def on_apply_refinement(
        session: SearchSession | None,
        ref_id: str | None,
        refine_mode: bool,
        help_open: bool,
    ):
        session = _ensure_session(session)
        had_pending = session.has_pending_judgments()
        msg = session.refine(gallery)
        if had_pending:
            gr.Info(f"Updated results (Round {session.round_num}).")
        else:
            gr.Warning(msg)
        return _render_search_results(session, ref_id, refine_mode, help_open)

    def on_reset_feedback(
        session: SearchSession | None,
        ref_id: str | None,
        refine_mode: bool,
        help_open: bool,
    ):
        session = _ensure_session(session)
        session.reset_feedback(gallery)
        gr.Info("Reset to original search results. Saved images preserved.")
        return _render_search_results(session, ref_id, refine_mode, help_open)

    def on_ref_upload(ref_image: Image.Image | None):
        return None, _ref_status_html(None, ref_image is not None)

    def on_clear_ref():
        return None, None, _ref_status_html(None, False)

    def on_use_as_reference(session: SearchSession | None, ref_id: str | None):
        session = _ensure_session(session)
        img_id = session.selected_image_id
        if not img_id or not gallery.has_image(img_id):
            gr.Warning("Select an image first.")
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
                gr.update(),
                gr.update(),
                gr.update(),
            )

        img_path = gallery.get_image_path(img_id)
        with Image.open(img_path) as im:
            pil_img = im.convert("RGB")
        gr.Info(f"Loaded image {img_id} as reference in Image + Text mode.")
        mode_vals = _mode_ui_updates(MODE_COMPOSED)
        return (
            session,
            img_id,
            *mode_vals,
            pil_img,
            _ref_status_html(img_id, True),
            gr.update(selected="tab_search"),
        )

    def on_select_saved(evt: gr.SelectData, session: SearchSession | None):
        session = _ensure_session(session)
        idx = int(evt.index)
        if 0 <= idx < len(session.bookmarks):
            img_id = session.bookmarks[idx]
            session.selected_image_id = img_id
            img_path = str(gallery.get_image_path(img_id)) if gallery.has_image(img_id) else None
            meta = (
                '<div class="cs-meta-clean">'
                f'<div class="cs-meta-header"><span class="cs-meta-title">Image {html.escape(img_id)}</span>'
                f'<span class="cs-icon-slot">{SVG_BOOKMARK_ON}<span>Saved</span></span></div>'
                '<div class="cs-meta-grid"><div><span class="cs-meta-label">Collection:</span>'
                '<span class="cs-meta-value">Saved Collection</span></div></div>'
                "</div>"
            )
            return session, gr.update(visible=True), img_path, meta
        return session, gr.update(visible=False), None, ""

    def on_remove_saved(session: SearchSession | None):
        session = _ensure_session(session)
        img_id = session.selected_image_id
        if img_id and session.is_bookmarked(img_id):
            _, msg = session.toggle_bookmark(img_id)
            gr.Info(msg)
        else:
            gr.Warning("Select a saved image first.")
        return (
            session,
            _bookmark_gallery_items(gallery, session),
            _saved_header_html(session),
            gr.update(visible=False),
            None,
            "",
        )

    initial_session = SearchSession()

    with gr.Blocks(title="Visual Search — CS419") as demo:
        session_state = gr.State(value=None)
        ref_id_state = gr.State(value=None)
        mode_state = gr.State(value=MODE_TEXT)
        refine_mode_state = gr.State(value=False)
        help_open_state = gr.State(value=False)

        gr.HTML(
            f'<div class="cs-brand">'
            f'<div class="cs-brand-title">Visual Search</div>'
            f'<div class="cs-brand-sub">{len(gallery):,} COCO images · CLIP ViT-L/14 · Exact Cosine Retrieval</div>'
            f"</div>"
        )

        with gr.Tabs(selected="tab_search") as top_tabs:
            # ── TAB 1: SEARCH ────────────────────────────────────────────────
            with gr.Tab("Search", id="tab_search"):
                # Centered Google-style search stage
                with gr.Column(elem_classes=["cs-search-stage"]):
                    # Clean segmented mode pill buttons
                    with gr.Row(elem_classes=["cs-mode-bar"]):
                        mode_text_btn = gr.Button(MODE_TEXT, variant="primary", size="sm")
                        mode_image_btn = gr.Button(MODE_IMAGE, variant="secondary", size="sm")
                        mode_comp_btn = gr.Button(MODE_COMPOSED, variant="secondary", size="sm")

                    # Same-row query input + Search button
                    with gr.Row(elem_classes=["cs-query-row"], equal_height=True) as query_row:
                        text_input = gr.Textbox(
                            label="Search",
                            show_label=False,
                            placeholder="Search images (e.g., a dog playing on the beach, red bus in rain)...",
                            lines=1,
                            scale=6,
                            container=False,
                        )
                        search_btn = gr.Button(
                            "Search",
                            variant="primary",
                            icon=_icon("search"),
                            scale=1,
                            elem_classes=["cs-search-btn"],
                        )

                    # Centered, non-overlapping Reference Image upload box
                    with gr.Column(visible=False, elem_classes=["cs-upload-stage"]) as upload_stage:
                        ref_image_input = gr.Image(
                            label="Reference Image",
                            type="pil",
                            height=220,
                            sources=["upload", "clipboard"],
                        )
                        with gr.Row(equal_height=True):
                            ref_status_html = gr.HTML(_ref_status_html(None, False))
                            clear_ref_btn = gr.Button("Clear", size="sm", scale=0)

                        with gr.Column(visible=False, elem_classes=["cs-img-search-wrap"]) as image_search_btn_wrap:
                            image_search_btn = gr.Button(
                                "Search by Image",
                                variant="primary",
                                icon=_icon("search"),
                            )

                        lambda_slider = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=RETRIEVAL_CONFIG.default_lambda,
                            step=0.05,
                            label="Modality Balance (0 = Image only, 1 = Text only)",
                            info="Blends visual similarity with textual guidance.",
                            visible=False,
                        )

                # Results toolbar (shown once a search has been performed)
                with gr.Row(visible=False, elem_classes=["cs-toolbar"]) as results_toolbar:
                    with gr.Column(scale=3):
                        toolbar_summary_html = gr.HTML("")
                    with gr.Column(scale=2):
                        with gr.Row():
                            refine_toggle_btn = gr.Button(
                                "Refine Results",
                                variant="secondary",
                                icon=_icon("sliders"),
                                size="sm",
                            )
                            help_toggle_btn = gr.Button(
                                "Help improve your engine",
                                variant="secondary",
                                icon=_icon("compass"),
                                size="sm",
                            )

                # Opt-in Refine / Voting Toolbar (hidden until user clicks Refine Results)
                with gr.Row(visible=False, elem_classes=["cs-refine-bar"]) as refine_bar:
                    with gr.Column(scale=3):
                        refine_status_html = gr.HTML(_refine_status_html(initial_session))
                    with gr.Column(scale=2):
                        with gr.Row():
                            apply_refine_btn = gr.Button("Apply Refinement", variant="secondary", size="sm")
                            reset_btn = gr.Button("Reset", icon=_icon("reset"), size="sm")
                            done_refine_btn = gr.Button("Done", size="sm")

                # Selected Image Inspector (hidden until a photo is clicked; cleared immediately on reload)
                with gr.Column(visible=False, elem_classes=["cs-inspector"]) as inspector_group:
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=1):
                            selected_preview = gr.Image(
                                label="Selected Image",
                                show_label=False,
                                interactive=False,
                                height=190,
                            )
                        with gr.Column(scale=3):
                            selected_info_html = gr.HTML("")
                            with gr.Row(visible=False) as voting_row:
                                rel_btn = gr.Button("Relevant", variant="secondary", icon=_icon("thumbs-up"), size="sm")
                                nonrel_btn = gr.Button("Not Relevant", variant="secondary", icon=_icon("thumbs-down"), size="sm")
                                remove_judge_btn = gr.Button("Remove Judgment", variant="secondary", icon=_icon("remove"), size="sm")
                            with gr.Row():
                                bookmark_btn = gr.Button("Save", variant="secondary", icon=_icon("bookmark"), size="sm")
                                use_ref_btn = gr.Button("Use as Reference", variant="secondary", icon=_icon("reference"), size="sm")
                                close_inspector_btn = gr.Button("Close", size="sm", scale=0)

                # Main results grid + slide-in "Help improve your engine" side panel
                with gr.Row():
                    with gr.Column(scale=3):
                        initial_empty_html = gr.HTML(
                            '<div class="cs-empty">Enter a description or switch to Image / Image + Text mode to search 5,000 COCO photographs.</div>'
                        )
                        main_gallery = gr.Gallery(
                            label="Results",
                            show_label=False,
                            columns=5,
                            rows=2,
                            height="auto",
                            object_fit="cover",
                            allow_preview=False,
                            visible=False,
                            elem_classes=["cs-gallery"],
                        )

                    # Slide-in / slide-out right side panel for MMR exploration
                    with gr.Column(scale=2, visible=False, elem_classes=["cs-side-panel"]) as side_panel:
                        with gr.Row(equal_height=True):
                            gr.HTML(
                                '<div class="cs-side-title">Help improve your engine</div>'
                                '<div class="cs-side-sub">Diverse candidates from ranks 11-60 (MMR). Click any photo to rate, save, or reuse.</div>'
                            )
                            close_help_btn = gr.Button("Close", size="sm", scale=0)
                        explore_gallery = gr.Gallery(
                            label="Help improve your engine",
                            show_label=False,
                            columns=2,
                            rows=3,
                            height="auto",
                            object_fit="cover",
                            allow_preview=False,
                            elem_classes=["cs-gallery"],
                        )

            # ── TAB 2: SAVED COLLECTION ──────────────────────────────────────
            with gr.Tab("Saved Collection", id="tab_saved"):
                saved_header_html = gr.HTML(_saved_header_html(initial_session))
                with gr.Column(visible=False, elem_classes=["cs-inspector"]) as saved_inspector:
                    with gr.Row():
                        with gr.Column(scale=1):
                            saved_preview = gr.Image(
                                label="Saved Image",
                                show_label=False,
                                interactive=False,
                                height=190,
                            )
                        with gr.Column(scale=3):
                            saved_info_html = gr.HTML("")
                            with gr.Row():
                                saved_use_ref_btn = gr.Button(
                                    "Use as Reference",
                                    variant="primary",
                                    icon=_icon("reference"),
                                    size="sm",
                                )
                                saved_remove_btn = gr.Button(
                                    "Remove from Saved",
                                    variant="secondary",
                                    icon=_icon("remove"),
                                    size="sm",
                                )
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

        # ── EVENT WIRING ─────────────────────────────────────────────────────
        mode_outputs = [
            mode_state,
            mode_text_btn,
            mode_image_btn,
            mode_comp_btn,
            query_row,
            upload_stage,
            image_search_btn_wrap,
            lambda_slider,
        ]
        mode_text_btn.click(fn=lambda: _mode_ui_updates(MODE_TEXT), outputs=mode_outputs)
        mode_image_btn.click(fn=lambda: _mode_ui_updates(MODE_IMAGE), outputs=mode_outputs)
        mode_comp_btn.click(fn=lambda: _mode_ui_updates(MODE_COMPOSED), outputs=mode_outputs)

        loading_clear_outputs = [inspector_group, selected_preview, selected_info_html]

        search_outputs = [
            session_state,
            ref_id_state,
            refine_mode_state,
            help_open_state,
            results_toolbar,
            toolbar_summary_html,
            refine_bar,
            refine_status_html,
            apply_refine_btn,
            inspector_group,
            selected_preview,
            selected_info_html,
            voting_row,
            initial_empty_html,
            main_gallery,
            side_panel,
            explore_gallery,
            bookmarks_gallery,
            saved_header_html,
            help_toggle_btn,
            refine_toggle_btn,
        ]
        search_inputs = [
            mode_state,
            text_input,
            ref_image_input,
            lambda_slider,
            session_state,
            ref_id_state,
            refine_mode_state,
            help_open_state,
        ]

        # Clear stale inspector immediately on submit, then run search
        search_btn.click(fn=on_start_loading, outputs=loading_clear_outputs).then(
            fn=on_search, inputs=search_inputs, outputs=search_outputs
        )
        text_input.submit(fn=on_start_loading, outputs=loading_clear_outputs).then(
            fn=on_search, inputs=search_inputs, outputs=search_outputs
        )
        image_search_btn.click(fn=on_start_loading, outputs=loading_clear_outputs).then(
            fn=on_search, inputs=search_inputs, outputs=search_outputs
        )

        ref_image_input.upload(
            fn=on_ref_upload,
            inputs=[ref_image_input],
            outputs=[ref_id_state, ref_status_html],
        )
        ref_image_input.clear(
            fn=on_clear_ref,
            outputs=[ref_image_input, ref_id_state, ref_status_html],
        )
        clear_ref_btn.click(
            fn=on_clear_ref,
            outputs=[ref_image_input, ref_id_state, ref_status_html],
        )

        refine_toggle_outputs = [
            refine_mode_state,
            refine_bar,
            refine_status_html,
            apply_refine_btn,
            voting_row,
            refine_toggle_btn,
        ]
        refine_toggle_btn.click(
            fn=on_toggle_refine_mode,
            inputs=[session_state, refine_mode_state],
            outputs=refine_toggle_outputs,
        )
        done_refine_btn.click(
            fn=on_exit_refine_mode,
            inputs=[session_state],
            outputs=refine_toggle_outputs,
        )

        help_toggle_outputs = [help_open_state, side_panel, help_toggle_btn]
        help_toggle_btn.click(
            fn=on_toggle_help_panel,
            inputs=[session_state, help_open_state],
            outputs=help_toggle_outputs,
        )
        close_help_btn.click(
            fn=on_close_help_panel,
            outputs=help_toggle_outputs,
        )

        # Lightweight photo selection (zero gallery reloads)
        select_outputs = [
            session_state,
            inspector_group,
            selected_preview,
            selected_info_html,
            voting_row,
        ]
        main_gallery.select(
            fn=on_select_main,
            inputs=[session_state, refine_mode_state],
            outputs=select_outputs,
        )
        explore_gallery.select(
            fn=on_select_explore,
            inputs=[session_state, refine_mode_state],
            outputs=select_outputs,
        )
        close_inspector_btn.click(
            fn=on_close_inspector,
            inputs=[session_state],
            outputs=[session_state, inspector_group, selected_preview, selected_info_html],
        )

        # Voting & bookmark actions (zero gallery reloads)
        judge_outputs = [
            session_state,
            selected_info_html,
            refine_status_html,
            apply_refine_btn,
        ]
        rel_btn.click(fn=lambda s: on_judge("relevant", s), inputs=[session_state], outputs=judge_outputs)
        nonrel_btn.click(fn=lambda s: on_judge("non_relevant", s), inputs=[session_state], outputs=judge_outputs)
        remove_judge_btn.click(fn=lambda s: on_judge("remove", s), inputs=[session_state], outputs=judge_outputs)

        bookmark_btn.click(
            fn=on_toggle_bookmark,
            inputs=[session_state],
            outputs=[session_state, selected_info_html, bookmarks_gallery, saved_header_html],
        )

        use_ref_outputs = [
            session_state,
            ref_id_state,
            *mode_outputs,
            ref_image_input,
            ref_status_html,
            top_tabs,
        ]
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

        apply_refine_btn.click(fn=on_start_loading, outputs=loading_clear_outputs).then(
            fn=on_apply_refinement,
            inputs=[session_state, ref_id_state, refine_mode_state, help_open_state],
            outputs=search_outputs,
        )
        reset_btn.click(fn=on_start_loading, outputs=loading_clear_outputs).then(
            fn=on_reset_feedback,
            inputs=[session_state, ref_id_state, refine_mode_state, help_open_state],
            outputs=search_outputs,
        )

        bookmarks_gallery.select(
            fn=on_select_saved,
            inputs=[session_state],
            outputs=[session_state, saved_inspector, saved_preview, saved_info_html],
        )
        saved_remove_btn.click(
            fn=on_remove_saved,
            inputs=[session_state],
            outputs=[
                session_state,
                bookmarks_gallery,
                saved_header_html,
                saved_inspector,
                saved_preview,
                saved_info_html,
            ],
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
    allowed_paths = [str(root), str(get_data_dir(root)), str(ICONS_DIR), str(PROJECT_ROOT)]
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
